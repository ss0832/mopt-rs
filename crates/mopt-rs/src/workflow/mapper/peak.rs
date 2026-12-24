//! Path peaks: the highest point of a path whose guesses gave no verified transition state
//! (`path_peaks=failed`, the default; `all`: of every path; `off`: none), saved as a record
//! `PP` with the minima on its two sides and the path between them. Such a path peak is saved
//! and is not in the network: it is no node and no edge, the report does not draw it, the
//! kinetics does not use it, and it joins nothing.
//!
//! A run that leaves out transition-state searches (`ts_searches`, [`SaddleSearches`]) keeps
//! the maxima of the paths in their place. Those have a [`Bound`]: they join their two minima
//! ([`super::Network::with_bounds`]) with an upper bound of the barrier.
//!
//! The ends come from the nearest minima of the energy along the path on both sides of the
//! peak (from the peak downwards as long as the energy falls), each minimized like the end of
//! an IRC and tested for separation. A peak whose two sides fall to one minimum is not kept.
//! The rules are in `docs/source/mapper_design.md` ("Path peaks").
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;

use super::afir::local_maxima;
use super::configuration::frame_extension;
use super::dissociation::dissociation_of;
use super::method::{Job, JobContext, JobOutcome, OptimizeRequest, PathPoint, Stage, Stationary};
use super::network::{IrcSide, Level};
use super::observers::PATHS_DIR;
use super::Configuration;
use crate::domain::Units;
use crate::error::MoptResult;

/// Which path peaks a run saves (`path_peaks`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PeakMode {
    /// None.
    Off,
    /// Those of the paths that gave no transition state (the default).
    #[default]
    Failed,
    /// That of every path.
    All,
}

impl PeakMode {
    /// The mode of the setting `text` (`failed`, `all`, `off`; `on` is `failed`).
    pub fn parse(text: &str) -> MoptResult<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "failed" | "on" | "true" | "yes" | "1" => Ok(Self::Failed),
            "all" => Ok(Self::All),
            "off" | "none" | "false" | "no" | "0" => Ok(Self::Off),
            other => Err(crate::error::MoptError::parse(format!(
                "path_peaks={other}: failed (the peak of a path that gave no transition state, \
                 the default), all, or off"
            ))),
        }
    }

    /// Its name in the settings.
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Failed => "failed",
            Self::All => "all",
        }
    }
}

/// For which guesses of a path the transition state is searched and its IRC computed
/// (`ts_searches`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SaddleSearches {
    /// For all of them (the default).
    #[default]
    All,
    /// For none: the exploration goes from path to path, and every maximum of a path stands in
    /// the network for the transition state (`docs/source/mapper.md`).
    None,
    /// For all but those of the steps that are fast whatever their transition state is.
    UnlessFast(FastSteps),
}

/// When a step is fast enough for its transition state not to matter.
///
/// A path between two minima passes the lowest pass between them or lies above it, so that its
/// highest energy is an upper bound of the energy of the transition state, and the rate
/// constant with it a lower bound. The energies are those of the surface; `margin` stands for
/// what a chain of points does not see between two of them and for the difference between
/// energies and free energies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastSteps {
    /// The rate constant (1/s) that both directions of a step must exceed.
    pub rate: f64,
    /// The temperature of the rate constants (K).
    pub temperature: f64,
    /// Added to the highest energy of the path (Hartree).
    pub margin: f64,
}

/// The rate constant a fast step exceeds by default (1/s).
pub const DEFAULT_FAST_RATE: f64 = 1.0e6;
/// The margin of the highest energy of a path by default (kJ/mol).
pub const DEFAULT_FAST_MARGIN_KJMOL: f64 = 10.0;

impl FastSteps {
    /// The highest barrier above a minimum (Hartree) of a step that counts as fast: from
    /// `rate = (k_B T / h) exp(-(barrier + margin) / k_B T)`. Negative: no step does.
    pub fn largest_barrier(&self) -> f64 {
        let kt = Units::BOLTZMANN_J_PER_K / Units::HARTREE_TO_JOULE * self.temperature;
        kt * (Units::BOLTZMANN_J_PER_K * self.temperature / (Units::PLANCK_J_S * self.rate)).ln()
            - self.margin
    }
}

/// Why a path peak stands in the network for a transition state that was not searched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StandsFor {
    /// The run searches no transition states ([`SaddleSearches::None`]).
    NotSearched,
    /// The step is fast ([`SaddleSearches::UnlessFast`]).
    FastStep,
}

impl StandsFor {
    /// Its name in the network file.
    pub fn name(self) -> &'static str {
        match self {
            Self::NotSearched => "not_searched",
            Self::FastStep => "fast_step",
        }
    }

    /// The one with the name `text`.
    pub fn of(text: &str) -> Option<Self> {
        [Self::NotSearched, Self::FastStep]
            .into_iter()
            .find(|s| s.name() == text)
    }
}

/// That a path peak stands for the transition state between its two ends.
#[derive(Debug, Clone, PartialEq)]
pub struct Bound {
    /// Why.
    pub reason: StandsFor,
    /// The highest energy on the way between the two minima (Hartree), an upper bound of the
    /// energy of the transition state: of the points of the path, with those computed between
    /// the highest and its neighbours and the parabola through the last three, and of the
    /// minimizations of its two sides.
    pub energy: f64,
    /// The energy along the way from the peak to the end on either side.
    pub sides: [IrcSide; 2],
}

/// What a path peak rests on.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PeakBasis {
    /// The method of the path (`neb of the AFIR path`, `AFIR path`, `gsm`, ...).
    pub method: String,
    /// The points of the path.
    pub points: usize,
    /// Whether the path method ended on its criteria.
    pub converged: bool,
    /// The transition-state searches from the maxima of the path that were tried and gave no
    /// transition state.
    pub searches: usize,
}

/// A path peak a job found.
#[derive(Debug, Clone)]
pub struct FoundPeak {
    /// The peak (no wavenumbers: it is no stationary point).
    pub point: Stationary,
    /// The minima (or dissociation channels) on its two sides, the side of the start of the
    /// path first; `None` where the minimization did not converge.
    pub ends: [Option<Stationary>; 2],
    /// What it rests on.
    pub basis: PeakBasis,
    /// The points of the path between the two sides, the peak among them.
    pub path: Vec<PathPoint>,
    /// The minimization of each side, from the path to the minimum.
    pub settles: [Vec<PathPoint>; 2],
    /// Where it stands for a transition state that was not searched.
    pub bound: Option<Bound>,
}

/// A path peak as the network file keeps it: a record beside the network, no node of it.
#[derive(Debug, Clone)]
pub struct PathPeak {
    /// Its number (index into [`super::Network::path_peaks`]; `PP0`, `PP1`, ...).
    pub id: usize,
    /// The level it was computed at.
    pub level: Level,
    /// The peak: a structure, or a point of plain variables.
    pub system: Configuration,
    /// Its energy (Hartree).
    pub energy: f64,
    /// The minima (or channels) on its two sides (nodes of the network), where they are known.
    pub ends: [Option<usize>; 2],
    /// `E(peak) - E(end)` for both ends where they are known (Hartree).
    pub barriers: [Option<f64>; 2],
    /// What it rests on.
    pub basis: PeakBasis,
    /// The job that found it.
    pub job: Option<usize>,
    /// Where it stands for a transition state that was not searched; `None`: a record beside
    /// the network.
    pub bound: Option<Bound>,
}

impl PathPeak {
    /// `PP3`.
    pub fn label(&self) -> String {
        format!("PP{}", self.id)
    }
}

/// The structure of the path peak `PP<id>`, relative to the run directory.
pub fn peak_structure_file(id: usize, variables: bool) -> String {
    format!(
        "{}/PP{id:06}.{}",
        super::store::STRUCTURES_DIR,
        frame_extension(variables)
    )
}

/// The path of the path peak `PP<id>` between its two ends, relative to the run directory.
pub fn peak_path_file(id: usize, variables: bool) -> String {
    format!("{PATHS_DIR}/PP{id:06}_path.{}", frame_extension(variables))
}

/// The highest inner maximum of the energy along `path`.
pub fn peak_index(path: &[PathPoint]) -> Option<usize> {
    local_maxima(path).first().copied()
}

/// The point of `path` where the energy stops falling from the point `peak` towards the start
/// (`forward` false) or the end of the path: the nearest minimum of the path energy on that
/// side, or the end of the path.
pub fn side_minimum(path: &[PathPoint], peak: usize, forward: bool) -> usize {
    let mut at = peak.min(path.len().saturating_sub(1));
    loop {
        let next = if forward {
            (at + 1 < path.len()).then_some(at + 1)
        } else {
            at.checked_sub(1)
        };
        match next {
            Some(n) if path[n].energy <= path[at].energy => at = n,
            _ => return at,
        }
    }
}

/// The highest energy near the point `at` of `path`: of the points, and of the parabola through
/// the three round `at` (spaced alike), which sees a top between two of them.
fn top_energy(path: &[PathPoint], at: usize) -> f64 {
    let e = path[at].energy;
    if at == 0 || at + 1 >= path.len() {
        return e;
    }
    let (a, b) = (path[at - 1].energy, path[at + 1].energy);
    let bend = a + b - 2.0 * e;
    if bend < 0.0 {
        e - (b - a) * (b - a) / (8.0 * bend)
    } else {
        e
    }
}

/// The rounds of [`sharpened`]: each halves the distance of the points round the top.
const TOP_ROUNDS: usize = 3;

/// `path` with more points round its maximum `at`: the energies half way to the neighbours of
/// the highest point, three times over (six energies), so that a top between two points of the
/// path is seen. The points lie on the straight line between their neighbours, so that the path
/// stays a way from one side to the other and its highest energy an upper bound of the pass.
/// A point whose energy cannot be computed ends it. `None`: the run was stopped.
fn sharpened(
    ctx: &mut JobContext<'_>,
    path: &[PathPoint],
    at: usize,
) -> MoptResult<Option<Vec<PathPoint>>> {
    let mut out = path.to_vec();
    let mut top = at;
    for _ in 0..TOP_ROUNDS {
        // The later one first: the earlier index stays what it is.
        for side in [top + 1, top.wrapping_sub(1)] {
            let (Some(near), Some(high)) = (out.get(side), out.get(top)) else {
                return Ok(Some(out));
            };
            let system = halfway(&high.system, &near.system)?;
            let energy = match ctx.jobs.energy(&system, None, "top of the path") {
                Ok(Some(e)) if e.is_finite() => e,
                Ok(None) => return Ok(None),
                Ok(Some(_)) | Err(_) => return Ok(Some(out)),
            };
            let point = PathPoint {
                system,
                energy,
                biased_energy: energy,
            };
            if side > top {
                out.insert(side, point);
            } else {
                out.insert(top, point);
                top += 1;
            }
        }
        // The highest of the five.
        top = (top - 1..=top + 1)
            .max_by(|&a, &b| out[a].energy.total_cmp(&out[b].energy))
            .unwrap_or(top);
    }
    Ok(Some(out))
}

/// The point half way from `a` to `b` (superposed on `a`; the nearest images in a cell).
fn halfway(a: &Configuration, b: &Configuration) -> MoptResult<Configuration> {
    let step = match (a, b) {
        (Configuration::Structure(x), Configuration::Structure(y)) if x.has_pbc() => {
            y.displacement_from(x)?
        }
        (Configuration::Structure(x), Configuration::Structure(y)) => {
            let (y, _) = crate::coord::alignment::kabsch_align_bohr(y, x, false)?;
            y.displacement_from(x)?
        }
        _ => b.flat() - a.flat(),
    };
    a.displaced_along(&step, 0.5)
}

/// `path` with more points round each of the maxima `tops`. `None`: the run was stopped.
fn sharpened_at(
    ctx: &mut JobContext<'_>,
    path: &[PathPoint],
    mut tops: Vec<usize>,
) -> MoptResult<Option<Vec<PathPoint>>> {
    tops.sort_unstable_by(|a, b| b.cmp(a));
    let mut out = path.to_vec();
    for at in tops {
        match sharpened(ctx, &out, at)? {
            Some(p) => out = p,
            None => return Ok(None),
        }
    }
    Ok(Some(out))
}

/// The sides of a path that were minimized: their structures by the point they started from,
/// `None` where the minimization did not converge.
type Minimized = BTreeMap<usize, Option<(Stationary, Vec<PathPoint>)>>;

/// The minimum below the point `at` of `path`. `Ok(false)`: the run was stopped.
fn minimize_side(
    ctx: &mut JobContext<'_>,
    path: &[PathPoint],
    at: usize,
    name: &str,
    known: &mut Minimized,
    outcome: &mut JobOutcome,
) -> MoptResult<bool> {
    if known.contains_key(&at) {
        return Ok(true);
    }
    let end = ctx.jobs.optimize(
        &path[at].system,
        &OptimizeRequest {
            label: format!("path peak end ({name})"),
            stage: Stage::Minimum,
            terms: Vec::new(),
            along: None,
        },
        ctx.frames,
    )?;
    if end.interrupted {
        return Ok(false);
    }
    if !end.converged {
        outcome.warnings.push(format!(
            "the minimization of the {name} side of a path peak did not converge; that end of \
             the peak is not known"
        ));
        known.insert(at, None);
        return Ok(true);
    }
    let molecules = dissociation_of(ctx, &end.system, false, &mut outcome.warnings)?;
    if ctx.jobs.stop_requested() {
        return Ok(false);
    }
    let apart = molecules.as_ref().is_some_and(|d| d.separated);
    let settle = end.path;
    let minimum = Stationary {
        index_wavenumbers: if apart { None } else { end.index_wavenumbers },
        energy: match &molecules {
            Some(d) if apart => d.energy,
            _ => end.energy,
        },
        system: end.system,
        wavenumbers: if apart { None } else { end.wavenumbers },
        dissociation: molecules,
    };
    known.insert(at, Some((minimum, settle)));
    Ok(true)
}

/// What came of a peak whose sides were minimized.
enum Sides {
    /// The run was stopped.
    Stopped,
    /// No side was minimized.
    Unknown,
    /// Both sides fall to one minimum.
    Same,
    /// A peak between two minima (or with one side known).
    Peak(Box<FoundPeak>),
}

/// The peak `at` of `path` with the minima on its two sides.
fn peak_at(
    ctx: &mut JobContext<'_>,
    path: &[PathPoint],
    at: usize,
    basis: &PeakBasis,
    known: &mut Minimized,
    outcome: &mut JobOutcome,
) -> MoptResult<Sides> {
    let sides = [side_minimum(path, at, false), side_minimum(path, at, true)];
    for (s, name) in ["backward", "forward"].into_iter().enumerate() {
        if !minimize_side(ctx, path, sides[s], name, known, outcome)? {
            return Ok(Sides::Stopped);
        }
    }
    let mut ends: [Option<Stationary>; 2] = [None, None];
    let mut settles: [Vec<PathPoint>; 2] = [Vec::new(), Vec::new()];
    for s in 0..2 {
        if let Some(Some((end, settle))) = known.get(&sides[s]) {
            ends[s] = Some(end.clone());
            settles[s] = settle.clone();
        }
    }
    match &ends {
        [None, None] => return Ok(Sides::Unknown),
        [Some(a), Some(b)]
            if a.system
                .same_as(a.energy, &b.system, b.energy, ctx.matcher)? =>
        {
            return Ok(Sides::Same)
        }
        _ => {}
    }
    let peak = &path[at];
    Ok(Sides::Peak(Box::new(FoundPeak {
        point: Stationary {
            index_wavenumbers: None,
            system: peak.system.clone(),
            energy: peak.energy,
            wavenumbers: None,
            dissociation: None,
        },
        ends,
        basis: basis.clone(),
        path: path[sides[0]..=sides[1]].to_vec(),
        settles,
        bound: None,
    })))
}

/// The peak `at` of `path` as the bound of the transition state between the ends of `found`:
/// `None` where an end is not known.
fn bound_of(
    path: &[PathPoint],
    at: usize,
    found: &FoundPeak,
    reason: StandsFor,
) -> MoptResult<Option<Bound>> {
    if found.ends.iter().any(Option::is_none) {
        return Ok(None);
    }
    let from = side_minimum(path, at, false);
    // The ways from the peak to the two minima.
    let ways: [Vec<&PathPoint>; 2] = [
        found.path[..=at - from]
            .iter()
            .rev()
            .chain(&found.settles[0])
            .collect(),
        found.path[at - from..]
            .iter()
            .chain(&found.settles[1])
            .collect(),
    ];
    let energy = ways
        .iter()
        .flatten()
        .map(|p| p.energy)
        .filter(|e| e.is_finite())
        .fold(top_energy(path, at), f64::max);
    let mut sides = [IrcSide::default(), IrcSide::default()];
    for ((side, way), name) in sides.iter_mut().zip(&ways).zip(["backward", "forward"]) {
        side.name = name.to_string();
        side.end = "minimum".to_string();
        let mut length = 0.0;
        for (k, p) in way.iter().enumerate() {
            if k > 0 {
                length += p.system.mass_weighted_distance(&way[k - 1].system)?;
            }
            side.arc_lengths.push(length);
            side.energies.push(p.energy);
        }
    }
    Ok(Some(Bound {
        reason,
        energy,
        sides,
    }))
}

/// Keep the highest maximum of `path` as a path peak in `outcome` (see the module text), where
/// the run keeps the peak of such a path: `found` says whether the job got a transition state
/// from the path (a new one or a known one), and `basis` what the path is. Returns `false`
/// when the run was stopped.
pub fn keep_path_peak(
    job: &Job,
    ctx: &mut JobContext<'_>,
    path: &[PathPoint],
    found: bool,
    basis: PeakBasis,
    outcome: &mut JobOutcome,
) -> MoptResult<bool> {
    match ctx.jobs.path_peaks() {
        PeakMode::Off => return Ok(true),
        PeakMode::Failed if found => return Ok(true),
        PeakMode::Failed | PeakMode::All => {}
    }
    let Some(at) = peak_index(path) else {
        return Ok(true);
    };
    let peak = match peak_at(ctx, path, at, &basis, &mut Minimized::new(), outcome)? {
        Sides::Stopped => return Ok(false),
        Sides::Unknown => {
            ctx.jobs.note(&format!(
                "Job {}: neither side of the highest point of the path was minimized; no path \
                 peak is kept.",
                job.id
            ));
            return Ok(true);
        }
        Sides::Same => {
            ctx.jobs.note(&format!(
                "Job {}: both sides of the highest point of the path fall to the same minimum; \
                 no path peak is kept.",
                job.id
            ));
            return Ok(true);
        }
        Sides::Peak(p) => *p,
    };
    ctx.jobs.note(&format!(
        "Job {}: {} ({}); its highest point (point {} of {}, E = {:.10} Hartree) is saved as a \
         path peak, which is no verified transition state and no part of the network.",
        job.id,
        if found {
            "the peak of the path"
        } else {
            "no transition state from the path"
        },
        basis.method,
        at + 1,
        path.len(),
        peak.point.energy
    ));
    outcome.peaks.push(peak);
    Ok(true)
}

/// Every maximum of `path` with the minima on its two sides, each standing for the transition
/// state that is not searched ([`SaddleSearches::None`]). Returns `false` when the run was
/// stopped.
fn keep_all_peaks(
    job: &Job,
    ctx: &mut JobContext<'_>,
    path: &[PathPoint],
    basis: &PeakBasis,
    outcome: &mut JobOutcome,
) -> MoptResult<bool> {
    let Some(path) = sharpened_at(ctx, path, local_maxima(path))? else {
        return Ok(false);
    };
    let path = path.as_slice();
    let mut tops = local_maxima(path);
    tops.sort_unstable();
    let mut known = Minimized::new();
    let mut kept = 0;
    for &at in &tops {
        match peak_at(ctx, path, at, basis, &mut known, outcome)? {
            Sides::Stopped => return Ok(false),
            Sides::Unknown | Sides::Same => {}
            Sides::Peak(mut p) => {
                p.bound = bound_of(path, at, &p, StandsFor::NotSearched)?;
                outcome.peaks.push(*p);
                kept += 1;
            }
        }
    }
    ctx.jobs.note(&format!(
        "Job {}: {}: {} between two minima, of {} maxima; transition states are not searched \
         (ts_searches=none).",
        job.id,
        basis.method,
        if kept == 1 {
            "1 path peak".to_string()
        } else {
            format!("{kept} path peaks")
        },
        tops.len()
    ));
    Ok(true)
}

/// The maxima of `path` that `guesses` belong to and whose steps are fast by `fast`, kept as
/// path peaks that stand for their transition states: for every guess, whether it is one of
/// those. `None`: the run was stopped.
fn keep_fast_peaks(
    job: &Job,
    ctx: &mut JobContext<'_>,
    guesses: &[super::follow::Guess],
    path: &[PathPoint],
    fast: FastSteps,
    basis: &PeakBasis,
    outcome: &mut JobOutcome,
) -> MoptResult<Option<Vec<bool>>> {
    let limit = fast.largest_barrier();
    // The minimizations only lower the ends and more points only raise the top: a step that is
    // too slow by the points of the path is too slow.
    let too_slow = |path: &[PathPoint], at: usize| {
        let top = top_energy(path, at);
        [false, true]
            .into_iter()
            .any(|forward| top - path[side_minimum(path, at, forward)].energy > limit)
    };
    let mut tops = local_maxima(path);
    tops.retain(|&at| !too_slow(path, at));
    let Some(path) = sharpened_at(ctx, path, tops)? else {
        return Ok(None);
    };
    let path = path.as_slice();
    let mut known = Minimized::new();
    let mut skipped = vec![false; guesses.len()];
    for at in local_maxima(path) {
        let sides = [side_minimum(path, at, false), side_minimum(path, at, true)];
        // Its guesses: those whose nearest point of the path lies between its two sides.
        let mut of_it = Vec::new();
        for (k, g) in guesses.iter().enumerate() {
            if super::follow::nearest_point(path, &g.system)?
                .is_some_and(|p| p > sides[0] && p < sides[1])
            {
                of_it.push(k);
            }
        }
        if of_it.is_empty() || too_slow(path, at) {
            continue;
        }
        match peak_at(ctx, path, at, basis, &mut known, outcome)? {
            Sides::Stopped => return Ok(None),
            Sides::Unknown => {}
            // No step between two minima: nothing for its transition state to join. Its
            // search goes on, as without the setting.
            Sides::Same => {}
            Sides::Peak(mut p) => {
                let apart = p
                    .ends
                    .iter()
                    .flatten()
                    .any(|e| e.dissociation.as_ref().is_some_and(|d| d.separated));
                let Some(bound) = bound_of(path, at, &p, StandsFor::FastStep)? else {
                    continue;
                };
                let barriers: Vec<f64> = p
                    .ends
                    .iter()
                    .flatten()
                    .map(|e| bound.energy - e.energy)
                    .collect();
                // The rate of an association depends on the concentration: it is not judged.
                if apart || barriers.iter().any(|b| *b > limit) {
                    continue;
                }
                let kj = Units::HARTREE_TO_KJ_MOL;
                ctx.jobs.note(&format!(
                    "Job {}: the step through point {} of the {} is fast: at most {:.1} and \
                     {:.1} kJ/mol above its two minima (limit {:.1} with a margin of {:.1}, for \
                     {:.1e} 1/s at {} K). Its transition state is not searched; the point is \
                     kept as a path peak.",
                    job.id,
                    at + 1,
                    basis.method,
                    barriers[0] * kj,
                    barriers[1] * kj,
                    limit * kj,
                    fast.margin * kj,
                    fast.rate,
                    fast.temperature
                ));
                p.bound = Some(bound);
                outcome.peaks.push(*p);
                for k in of_it {
                    skipped[k] = true;
                }
            }
        }
    }
    Ok(Some(skipped))
}

/// Follow the `guesses` taken from `path` ([`super::follow::follow_guesses`]) as far as the run
/// searches transition states ([`SaddleSearches`]), and keep the peak of the path where the
/// run keeps it: with `path_peaks=failed` when none of the guesses led to a transition state.
/// `method` names the path, `converged` says whether its method ended on its criteria. Returns
/// `false` when the run was stopped.
pub fn follow_with_peak(
    job: &Job,
    ctx: &mut JobContext<'_>,
    guesses: &[super::follow::Guess],
    path: &[PathPoint],
    method: &str,
    converged: bool,
    outcome: &mut JobOutcome,
) -> MoptResult<bool> {
    let mut basis = PeakBasis {
        method: method.to_string(),
        points: path.len(),
        converged,
        searches: 0,
    };
    let slow: Vec<super::follow::Guess>;
    let guesses = match ctx.jobs.saddle_searches() {
        SaddleSearches::All => guesses,
        SaddleSearches::None => return keep_all_peaks(job, ctx, path, &basis, outcome),
        SaddleSearches::UnlessFast(fast) => {
            let Some(skipped) = keep_fast_peaks(job, ctx, guesses, path, fast, &basis, outcome)?
            else {
                return Ok(false);
            };
            slow = guesses
                .iter()
                .zip(&skipped)
                .filter(|(_, skip)| !**skip)
                .map(|(g, _)| g.clone())
                .collect();
            if slow.is_empty() && !guesses.is_empty() {
                return Ok(true);
            }
            &slow
        }
    };
    let before = (outcome.reactions.len(), outcome.known.len());
    if !super::follow::follow_guesses_on(job, ctx, guesses, path, outcome)? {
        return Ok(false);
    }
    let found = (outcome.reactions.len(), outcome.known.len()) != before;
    basis.searches = guesses.len();
    keep_path_peak(job, ctx, path, found, basis, outcome)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::workflow::mapper::configuration::VariablePoint;
    use crate::workflow::mapper::Configuration;

    fn path(energies: &[f64]) -> Vec<PathPoint> {
        energies
            .iter()
            .enumerate()
            .map(|(k, &e)| PathPoint {
                system: Configuration::Variables(VariablePoint {
                    names: std::sync::Arc::new(vec!["x".to_string()]),
                    values: faer::Col::from_fn(1, |_| k as f64),
                }),
                energy: e,
                biased_energy: e,
            })
            .collect()
    }

    #[test]
    fn the_peak_is_the_highest_inner_maximum_and_its_sides_the_nearest_minima() {
        // A shallow maximum, a minimum, the highest maximum, a shoulder, the end.
        let p = path(&[0.0, 0.4, 0.2, 1.0, 0.6, 0.6, 0.3, 0.5]);
        assert_eq!(peak_index(&p), Some(3));
        assert_eq!(side_minimum(&p, 3, false), 2);
        assert_eq!(side_minimum(&p, 3, true), 6);
        // A path that only rises or only falls has no peak.
        assert_eq!(peak_index(&path(&[0.0, 0.1, 0.2])), None);
        assert_eq!(peak_index(&path(&[0.3, 0.1, 0.0])), None);
        // The sides of a peak next to the ends of the path are those ends.
        let q = path(&[0.0, 1.0, 0.5]);
        assert_eq!(peak_index(&q), Some(1));
        assert_eq!(
            (side_minimum(&q, 1, false), side_minimum(&q, 1, true)),
            (0, 2)
        );
    }
}
