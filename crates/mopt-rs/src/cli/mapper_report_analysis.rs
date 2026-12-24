//! The network analyses of the report of `run_mapper`, computed by mopt-rs and put in the page
//! as data (`analysis` of the data of the page) and as tables that stand without scripts:
//!
//! - **clusters by barriers**: the merges of the minima by the energies of the transition
//!   states and by the barriers ([`crate::analysis::network_kinetics::clusters`]), for the
//!   slider of the page;
//! - **transition path theory** between a start set and an end set of minima
//!   ([`crate::analysis::network_kinetics::tpt`]): committors, reactive fluxes, the rate, the
//!   share of every end (selectivity), the pathways of the net flux, the most probable paths
//!   with their energetic span ([`crate::analysis::network_kinetics::span`]), and, at a time
//!   `t`, the populations of the ends and the degrees of rate control of the transition states
//!   and minima ([`crate::kinetics::sensitivity`]);
//! - **metastable sets**: the slowest relaxations and PCCA+
//!   ([`crate::analysis::network_kinetics::pcca`]);
//! - **maps** besides classical scaling: principal components, t-SNE, UMAP, GTM
//!   ([`crate::analysis::embedding`]).
//!
//! The kinetics are those of the energies of the page as the page has them (rounded to the
//! digits of its data), with the gas constant and `k_B / h` of its script, so that the script
//! of the page, which computes transition path theory again for the starts and ends chosen in
//! the page, gives the same numbers for the default choice (`window.moptReport.checkKinetics()`
//! of the page). The default choice: the start set is the minima of the starting structures of
//! the run (the lowest minimum without them); the network is the part of the minima shown that
//! links join to the first of them; the end set is the goal of a goal-directed run where it is
//! there, otherwise the minima of every other chemical species (by SMILES), otherwise the lowest
//! other minimum. `-report_opt tpt_start=` and `tpt_end=` choose others.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::time::Instant;

use faer::Mat;

use super::mapper_report_data::{json_string, number, point_distances, View};
use super::mapper_report_figures::escape;
use crate::analysis::embedding::{gtm, tsne, umap};
use crate::analysis::network_kinetics::clusters::{barrier, merge_tree, Merge};
use crate::analysis::network_kinetics::pcca::{
    pcca_plus, propose_sets, slow_modes, Pcca, SlowModes,
};
use crate::analysis::network_kinetics::span::{energetic_span, EnergeticSpan};
use crate::analysis::network_kinetics::tpt::{pathways, ranked_paths, tpt, Path, Tpt};
use crate::analysis::network_kinetics::{Barrier, FluxNetwork};
use crate::analysis::path_map::{cartesian_variables, classical_mds, principal_components};
use crate::domain::Units;
use crate::kinetics::conditions::{Clamp, Conditions};
use crate::kinetics::network::{Bottleneck, KineticNetwork, KineticState};
use crate::kinetics::rate::eyring::Eyring;
use crate::kinetics::RateSet;

/// The most metastable sets looked for.
pub const MOST_SETS: usize = 10;

/// `k_B / h` (1/(s K)) as the script of the page has it.
pub const KB_OVER_H: f64 = 2.083661912e10;

/// The gas constant in the unit of the page (per K) as the script of the page has it (values of
/// plain variables are taken as kcal/mol).
pub fn gas_constant(unit: &str) -> f64 {
    match unit {
        "kJ/mol" => 8.314462618e-3,
        "eV" => 8.617333262e-5,
        "Hartree" => 3.166811563e-6,
        _ => 1.987204259e-3,
    }
}

/// Which energies the analyses take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// The energies of the nodes.
    Electronic,
    /// Their Gibbs free energies.
    Free,
}

impl Axis {
    /// `e` or `g`, as the data of the page name them.
    pub fn key(self) -> &'static str {
        match self {
            Self::Electronic => "e",
            Self::Free => "g",
        }
    }
}

/// Transition path theory of the default start and end sets, and what follows from it.
#[derive(Debug, Clone)]
pub struct Reaction {
    /// The minima of the part of the network (indices into [`View::minima`]).
    pub states: Vec<usize>,
    /// The link of every edge of the flux network (indices into [`View::links`]).
    pub edge_links: Vec<usize>,
    /// The start set (indices into the minima shown).
    pub a: Vec<usize>,
    /// The end set.
    pub b: Vec<usize>,
    /// How the sets were chosen.
    pub rule: String,
    /// The theory (indices of its states into `states`).
    pub tpt: Tpt,
    /// The pathways of the net flux (states: minima shown; edges: links).
    pub pathways: Vec<Path>,
    /// The most probable paths (the same indices).
    pub ranked: Vec<Path>,
    /// The energetic span of every ranked path.
    pub spans: Vec<Option<EnergeticSpan>>,
    /// The rate back from the end, `k_BA = F / sum_i pi_i q+_i` (1/s).
    pub rate_back: f64,
    /// The time of the products and the rate control (s), and how it was chosen.
    pub time: Option<(f64, String)>,
    /// The populations and the degrees of rate control at that time.
    pub products: Option<Products>,
}

/// Transition path theory between chemical species: the network of the part of the start with
/// every species at equilibrium inside ([`FluxNetwork::lumped`]; the conformers of a species
/// taken to change into each other quickly), from the species of the start set to the species
/// of the end set.
#[derive(Debug, Clone)]
pub struct SpeciesReaction {
    /// The species of every state (indices into [`View::species`]).
    pub species: Vec<usize>,
    /// The most stable conformer of every state on the axis (an index into the minima shown).
    pub lowest: Vec<usize>,
    /// The link of every edge with the largest flux between its two species (the lowest
    /// transition state between them; indices into [`View::links`]).
    pub edge_links: Vec<usize>,
    /// The number of links every edge sums.
    pub edge_counts: Vec<usize>,
    /// The theory (its states those above).
    pub tpt: Tpt,
    /// The pathways of the net flux (states: species; edges: the links above).
    pub pathways: Vec<Path>,
    /// The most probable paths (the same).
    pub ranked: Vec<Path>,
    /// The energetic span of every ranked path, on the most stable conformers of its species.
    pub spans: Vec<Option<EnergeticSpan>>,
}

/// The populations of the ends at a time and the degrees of rate control.
#[derive(Debug, Clone)]
pub struct Products {
    /// The minima of the kinetics (indices into the minima shown).
    pub states: Vec<usize>,
    /// Their populations at the time.
    pub populations: Vec<f64>,
    /// Whether the kinetics is of the whole part of the network (otherwise of the minima of the
    /// pathways).
    pub whole: bool,
    /// The population of the end set together.
    pub value: f64,
    /// The degree of rate control of every link of the kinetics (link index, value).
    pub links: Vec<(usize, f64)>,
    /// That of every minimum (index into the minima shown, value).
    pub minima: Vec<(usize, f64)>,
    /// `t (dy/dt) / y`, which the degrees of the links sum to.
    pub time_scaling: f64,
}

/// The ratio of the rates before and after the slow processes below which the sets of PCCA+ are not
/// called metastable: within a set the population then has no time to settle before it leaves.
const CLEAR_GAP: f64 = 10.0;

/// The crispness below which the minima do not belong clearly to one set.
const CLEAR_CRISPNESS: f64 = 0.9;

impl Spectral {
    /// Why the sets are not to be read as metastable states with rates between them (empty where
    /// they may be): no clear gap after the slow processes, blurred memberships, or a rate of the
    /// coarse-grained generator below zero, which no jump process between the sets has.
    pub fn doubts(&self) -> Vec<String> {
        let mut out = Vec::new();
        let rates = &self.modes.rates;
        if let (Some(slow), Some(fast)) = (
            rates.get(self.sets.wrapping_sub(2)),
            rates.get(self.sets - 1),
        ) {
            if *slow > 0.0 && fast / slow < CLEAR_GAP {
                out.push(format!(
                    "the relaxations inside the sets are only {} times as fast as those between them",
                    number(fast / slow, 1)
                ));
            }
        }
        if let Some(p) = &self.pcca {
            if p.crispness < CLEAR_CRISPNESS {
                out.push(format!(
                    "the memberships are blurred (crispness {})",
                    number(p.crispness, 2)
                ));
            }
            let m = p.coarse.nrows();
            let most = (0..m).map(|i| p.coarse[(i, i)].abs()).fold(0.0, f64::max);
            let negative =
                (0..m).any(|i| (0..m).any(|j| i != j && p.coarse[(i, j)] < -1e-6 * most));
            if negative {
                out.push(
                    "some rates between the sets come out negative, so that the sets do not follow \
                     rate equations of their own"
                        .to_string(),
                );
            }
        }
        out
    }
}

/// The slow relaxations and the metastable sets.
#[derive(Debug, Clone)]
pub struct Spectral {
    /// The minima (indices into the minima shown).
    pub states: Vec<usize>,
    /// The slow modes.
    pub modes: SlowModes,
    /// The number of sets taken, and that of the largest gap with its ratio.
    pub sets: usize,
    /// The number of sets of the largest gap.
    pub proposed: usize,
    /// Its ratio `mu_m / mu_(m-1)`.
    pub gap: f64,
    /// PCCA+ of `sets` sets.
    pub pcca: Option<Pcca>,
}

/// The analyses of a view.
#[derive(Debug, Clone)]
pub struct Analysis {
    /// The energies of the kinetics and the clusters.
    pub axis: Axis,
    /// `k_B T` in the unit of the page.
    pub kt: f64,
    /// `ln(k_B T / h)` (1/s).
    pub ln_prefactor: f64,
    /// The energy of every minimum shown on the axis (the unit of the page, as in its data).
    pub energies: Vec<f64>,
    /// The top of every link on the axis (NaN where it has none).
    pub tops: Vec<f64>,
    /// What the analyses left out or assumed.
    pub notes: Vec<String>,
    /// The merges by the tops and by the barriers, of the axes the page has.
    pub clusters: Vec<(Axis, Vec<Merge>, Vec<Merge>)>,
    /// Transition path theory of the default sets.
    pub reaction: Option<Reaction>,
    /// The same between the chemical species of those sets.
    pub species_reaction: Option<SpeciesReaction>,
    /// The metastable sets.
    pub spectral: Option<Spectral>,
    /// The maps: name, places of the nodes shown, the shares of the axes (principal components).
    pub maps: Vec<(&'static str, Vec<[f64; 2]>, Vec<f64>)>,
    /// Why maps are missing.
    pub map_notes: Vec<String>,
    /// The time every part took (s; not in the page, which is the same every time it is
    /// written).
    pub seconds: Vec<(&'static str, f64)>,
}

/// `v` as the data of the page write it with `digits` decimals, read back.
fn as_written(v: f64, digits: usize) -> f64 {
    number(v, digits).parse().unwrap_or(f64::NAN)
}

/// The energies of the minima shown and the tops of the links on `axis`, as the page has them
/// (`None`: the page has no such energies).
fn axis_energies(view: &View<'_>, axis: Axis) -> Option<(Vec<f64>, Vec<f64>)> {
    let digits = view.options.unit.digits() + 2;
    let node = |id: usize| view.network.node(id).ok();
    match axis {
        Axis::Electronic => Some((
            view.minima
                .iter()
                .map(|&id| as_written(view.rel_of(id), digits))
                .collect(),
            view.links
                .iter()
                .map(|l| as_written(view.rel_of(l.node), digits))
                .collect(),
        )),
        Axis::Free => {
            if !view.free_energies {
                return None;
            }
            let low = view
                .minima
                .iter()
                .filter_map(|&id| node(id).and_then(|n| n.free_energy))
                .fold(f64::INFINITY, f64::min);
            let g = |id: usize| {
                node(id)
                    .and_then(|n| n.free_energy)
                    .map_or(f64::NAN, |g| as_written(view.diff(g - low), digits))
            };
            let tops: Vec<f64> = view.links.iter().map(|l| g(l.node)).collect();
            tops.iter()
                .any(|t| t.is_finite())
                .then(|| (view.minima.iter().map(|&id| g(id)).collect(), tops))
        }
    }
}

/// The minima shown named by `labels` (`EQ3` or `3`), and the labels not found.
fn named(view: &View<'_>, labels: &[String]) -> (Vec<usize>, Vec<String>) {
    let mut found = Vec::new();
    let mut missing = Vec::new();
    for l in labels {
        let want = l.trim().to_ascii_uppercase();
        let want = if want.chars().all(|c| c.is_ascii_digit()) {
            format!("EQ{want}")
        } else {
            want
        };
        match (0..view.minima.len()).find(|&i| view.label_of(view.minima[i]) == want) {
            Some(i) => found.push(i),
            None => missing.push(l.clone()),
        }
    }
    found.sort_unstable();
    found.dedup();
    (found, missing)
}

/// The analyses of `view`.
pub fn analyse(view: &View<'_>) -> Analysis {
    let o = &view.options;
    let unit = o.unit.label();
    let kt = gas_constant(unit) * o.temperature;
    let ln_prefactor = (KB_OVER_H * o.temperature).ln();
    let mut notes = Vec::new();
    let mut seconds = Vec::new();
    let free = axis_energies(view, Axis::Free);
    let electronic = axis_energies(view, Axis::Electronic);
    // The free energies where every minimum shown and every saddle point of its links has one;
    // a link without one would drop out of the kinetics (its rate has no free energy), so with
    // any such link the analyses take the electronic energies and say why.
    let missing = free
        .as_ref()
        .map_or(0, |(_, t)| t.iter().filter(|t| !t.is_finite()).count());
    let (axis, (energies, tops)) = match (&free, &electronic) {
        (Some(f), _) if missing == 0 => (Axis::Free, f.clone()),
        (_, Some(e)) => (Axis::Electronic, e.clone()),
        (Some(f), None) => (Axis::Free, f.clone()),
        (None, None) => (Axis::Electronic, (Vec::new(), Vec::new())),
    };
    if free.is_some() && missing > 0 {
        notes.push(format!(
            "{missing} saddle point(s) of the links shown have no free energy (no vibrations: \
             a transition state without its Hessian, or a crossing point without the check \
             within its seam): the analyses take the electronic energies, and the page starts on \
             them; on \"Energies: free\" those links are left out"
        ));
    }
    if view.network.variables.is_some() {
        notes.push(
            "The values of the objective are taken as kcal/mol for the rate constants.".to_string(),
        );
    }
    // The clusters of every axis the page has.
    let mut clusters = Vec::new();
    for (ax, energy) in [(Axis::Electronic, &electronic), (Axis::Free, &free)] {
        let Some((e, t)) = energy else {
            continue;
        };
        let pairs = |height: &dyn Fn(usize) -> f64| -> Vec<(usize, usize, f64, usize)> {
            view.links
                .iter()
                .enumerate()
                .filter_map(|(k, l)| {
                    let a = view.index(l.ends[0]).filter(|&i| i < view.minima.len())?;
                    let b = view.index(l.ends[1]).filter(|&i| i < view.minima.len())?;
                    Some((a, b, height(k), k))
                })
                .collect()
        };
        let by_top = pairs(&|k| t[k]);
        let by_barrier = pairs(&|k| {
            let l = &view.links[k];
            match (view.index(l.ends[0]), view.index(l.ends[1])) {
                (Some(a), Some(b)) if a < e.len() && b < e.len() => barrier(t[k], e[a], e[b]),
                _ => f64::NAN,
            }
        });
        clusters.push((
            ax,
            merge_tree(view.minima.len(), &by_top),
            merge_tree(view.minima.len(), &by_barrier),
        ));
    }
    let mut out = Analysis {
        axis,
        kt,
        ln_prefactor,
        energies,
        tops,
        notes,
        clusters,
        reaction: None,
        species_reaction: None,
        spectral: None,
        maps: Vec::new(),
        map_notes: Vec::new(),
        seconds: Vec::new(),
    };
    if o.analysis && !out.energies.is_empty() {
        let start = Instant::now();
        kinetic_analyses(view, &mut out);
        seconds.push(("kinetics", start.elapsed().as_secs_f64()));
    }
    let start = Instant::now();
    maps(view, &mut out, &mut seconds);
    seconds.push(("maps", start.elapsed().as_secs_f64()));
    out.seconds = seconds;
    out
}

/// Transition path theory and PCCA+ of the part of the network of the start set.
fn kinetic_analyses(view: &View<'_>, out: &mut Analysis) {
    let o = &view.options;
    let m = view.minima.len();
    let barriers: Vec<Barrier> = view
        .links
        .iter()
        .enumerate()
        .filter_map(|(k, l)| {
            let a = view.index(l.ends[0]).filter(|&i| i < m)?;
            let b = view.index(l.ends[1]).filter(|&i| i < m)?;
            (a != b && out.tops[k].is_finite()).then_some(Barrier {
                a,
                b,
                top: out.tops[k],
                link: k,
            })
        })
        .collect();
    let Ok(whole) = FluxNetwork::eyring(&out.energies, &barriers, out.kt, out.ln_prefactor) else {
        out.notes
            .push("The energies of the minima are not finite: no kinetics.".to_string());
        return;
    };
    // The start set.
    let mut rule = Vec::new();
    let (mut a, missing) = if o.tpt_start.is_empty() {
        let starts: BTreeSet<usize> = view.network.start_nodes().into_iter().collect();
        let found: Vec<usize> = (0..m)
            .filter(|&i| starts.contains(&view.minima[i]))
            .collect();
        if found.is_empty() {
            rule.push("the start is the lowest minimum (no input minimum is shown)".to_string());
            ((0..m.min(1)).collect(), Vec::new())
        } else {
            rule.push("the start is the minima of the input structures".to_string());
            (found, Vec::new())
        }
    } else {
        rule.push("the start is that of -report_opt tpt_start".to_string());
        named(view, &o.tpt_start)
    };
    if !missing.is_empty() {
        out.notes.push(format!(
            "tpt_start: {} not among the minima shown",
            missing.join(", ")
        ));
    }
    if a.is_empty() {
        out.notes
            .push("No start minimum: no transition path theory.".to_string());
        return;
    }
    let parts = whole.components();
    let part = parts[a[0]];
    let left_out = a.iter().filter(|&&i| parts[i] != part).count();
    if left_out > 0 {
        out.notes.push(format!(
            "{left_out} start minimum(s) are not joined to the first and are left out"
        ));
    }
    a.retain(|&i| parts[i] == part);
    let states: Vec<usize> = (0..m).filter(|&i| parts[i] == part).collect();
    if states.len() > o.analysis_most {
        out.notes.push(format!(
            "The part of the network of the start has {} minima, more than analysis_most = {}: \
             no transition path theory and no metastable sets (-report_opt analysis_most=N).",
            states.len(),
            o.analysis_most
        ));
        return;
    }
    let (net, edges) = whole.restricted(&states);
    let edge_links: Vec<usize> = edges.iter().map(|&e| whole.edges[e].link).collect();
    let local: BTreeMap<usize, usize> = states.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    // The end set.
    let (mut b, missing) = if o.tpt_end.is_empty() {
        default_ends(view, &states, &a, &mut rule)
    } else {
        rule.push("the end is that of -report_opt tpt_end".to_string());
        named(view, &o.tpt_end)
    };
    if !missing.is_empty() {
        out.notes.push(format!(
            "tpt_end: {} not among the minima shown",
            missing.join(", ")
        ));
    }
    b.retain(|i| local.contains_key(i) && !a.contains(i));
    if !b.is_empty() {
        let la: Vec<usize> = a.iter().map(|i| local[i]).collect();
        let lb: Vec<usize> = b.iter().map(|i| local[i]).collect();
        match tpt(&net, &la, &lb) {
            Ok(t) => {
                let to_view = |p: Path| Path {
                    states: p.states.iter().map(|&s| states[s]).collect(),
                    edges: p.edges.iter().map(|&e| edge_links[e]).collect(),
                    value: p.value,
                };
                let flux_paths: Vec<Path> = pathways(&net, &t, o.tpt_paths)
                    .into_iter()
                    .map(to_view)
                    .collect();
                let ranked: Vec<Path> = ranked_paths(&net, &t, o.tpt_paths)
                    .into_iter()
                    .map(to_view)
                    .collect();
                let spans = ranked.iter().map(|p| span_of(out, p)).collect();
                // The rate back from B, k_BA = F / sum pi q+, for the time of the products: a
                // tenth of the way of the end to its equilibrium share (a tenth of the start
                // reacted for a reaction downhill).
                let last_in_b: f64 =
                    t.pi.iter()
                        .zip(&t.forward)
                        .filter(|(_, q)| q.is_finite())
                        .map(|(p, q)| p * q)
                        .sum();
                let back = if last_in_b > 0.0 {
                    t.total() / last_in_b
                } else {
                    0.0
                };
                let relax = t.rate + back;
                let time = o
                    .tpt_time
                    .map(|t| (t, "-report_opt tpt_time".to_string()))
                    .or_else(|| {
                        (relax > 0.0 && relax.is_finite()).then(|| {
                            (
                                (10.0_f64 / 9.0).ln() / relax,
                                "ln(10/9) / (k_AB + k_BA): the end a tenth of the way to its \
                                 share at equilibrium (a tenth of the start reacted for a \
                                 reaction downhill)"
                                    .to_string(),
                            )
                        })
                    });
                let mut reaction = Reaction {
                    states: states.clone(),
                    edge_links: edge_links.clone(),
                    a: a.clone(),
                    b: b.clone(),
                    rule: rule.join("; "),
                    tpt: t,
                    rate_back: back,
                    pathways: flux_paths,
                    ranked,
                    spans,
                    time,
                    products: None,
                };
                if let Some((time, _)) = reaction.time {
                    match products(view, out, &reaction, time) {
                        Ok(p) => reaction.products = Some(p),
                        Err(e) => out.notes.push(format!(
                            "The populations at the time were not computed: {e}"
                        )),
                    }
                }
                out.reaction = Some(reaction);
                species_reaction(view, out, &net, &states, &a, &b);
            }
            Err(e) => out.notes.push(format!("Transition path theory: {e}")),
        }
    } else {
        out.notes
            .push("No end minimum is joined to the start: no transition path theory.".to_string());
    }
    // The metastable sets of the same part.
    if states.len() >= 3 {
        match slow_modes(&net, MOST_SETS, o.seed) {
            Ok(modes) => {
                let (proposed, gap) = propose_sets(&modes.rates, MOST_SETS);
                let sets = o
                    .pcca_sets
                    .unwrap_or(proposed)
                    .clamp(2, modes.vectors.ncols().max(2));
                if !modes.converged {
                    out.notes.push(format!(
                        "The slow relaxations did not settle in {} steps; they are shown as they \
                         were.",
                        modes.steps
                    ));
                }
                let pcca = match pcca_plus(&net, &modes, sets) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        out.notes.push(format!("PCCA+: {e}"));
                        None
                    }
                };
                out.spectral = Some(Spectral {
                    states,
                    modes,
                    sets,
                    proposed,
                    gap,
                    pcca,
                });
            }
            Err(e) => out.notes.push(format!("Slow relaxations: {e}")),
        }
    } else {
        out.notes.push(format!(
            "Metastable sets need at least three minima in the part of the start; it has {}.",
            states.len()
        ));
    }
}

/// The default end set: the goal, the minima of other species, or the lowest other minimum.
fn default_ends(
    view: &View<'_>,
    states: &[usize],
    a: &[usize],
    rule: &mut Vec<String>,
) -> (Vec<usize>, Vec<String>) {
    let inside: BTreeSet<usize> = states.iter().copied().collect();
    if let Some(goal) = view.network.goal_node().and_then(|g| view.index(g)) {
        if goal < view.minima.len() && inside.contains(&goal) && !a.contains(&goal) {
            rule.push("the end is the goal of the run".to_string());
            return (vec![goal], Vec::new());
        }
    }
    let species = view.species();
    if !species.is_empty() {
        let of: BTreeMap<usize, usize> = species
            .iter()
            .enumerate()
            .flat_map(|(k, s)| s.members.iter().map(move |&i| (i, k)))
            .collect();
        let start_species: BTreeSet<usize> = a.iter().filter_map(|i| of.get(i).copied()).collect();
        let ends: Vec<usize> = states
            .iter()
            .copied()
            .filter(|i| of.get(i).is_some_and(|s| !start_species.contains(s)))
            .collect();
        if !ends.is_empty() {
            rule.push(
                "the end is every minimum of the other chemical species (the products)".to_string(),
            );
            return (ends, Vec::new());
        }
    }
    rule.push("the end is the lowest other minimum (no other species)".to_string());
    (
        states
            .iter()
            .copied()
            .find(|i| !a.contains(i))
            .into_iter()
            .collect(),
        Vec::new(),
    )
}

/// Transition path theory between the chemical species of the part `states` (minima shown) of
/// the network `net` (its edges with the numbers of the links of the page): from the species of
/// the start minima `a` to those of the end minima `b` that are not species of the start.
/// Nothing (with a note) where the minima have no species or the ends are all conformers of the
/// start species.
fn species_reaction(
    view: &View<'_>,
    out: &mut Analysis,
    net: &FluxNetwork,
    states: &[usize],
    a: &[usize],
    b: &[usize],
) {
    let o = &view.options;
    let species = view.species();
    if species.is_empty() {
        return;
    }
    let of: BTreeMap<usize, usize> = species
        .iter()
        .enumerate()
        .flat_map(|(k, s)| s.members.iter().map(move |&i| (i, k)))
        .collect();
    // The species of the part in their order, and the group of every state.
    let present: BTreeSet<usize> = states.iter().filter_map(|i| of.get(i).copied()).collect();
    let list: Vec<usize> = present.into_iter().collect();
    let group_of_species: BTreeMap<usize, usize> =
        list.iter().enumerate().map(|(g, &k)| (k, g)).collect();
    let group: Vec<usize> = states
        .iter()
        .map(|i| of.get(i).map_or(usize::MAX, |k| group_of_species[k]))
        .collect();
    let (lumped, from) = net.lumped(&group, list.len());
    // The most stable conformer of every species in the part on the axis (ties: the first).
    let mut lowest = vec![usize::MAX; list.len()];
    for (s, &i) in states.iter().enumerate() {
        let g = group[s];
        if g < list.len() && (lowest[g] == usize::MAX || out.energies[i] < out.energies[lowest[g]])
        {
            lowest[g] = i;
        }
    }
    let groups_of = |minima: &[usize]| -> Vec<usize> {
        let set: BTreeSet<usize> = minima
            .iter()
            .filter_map(|i| of.get(i).map(|k| group_of_species[k]))
            .collect();
        set.into_iter().collect()
    };
    let ga = groups_of(a);
    let gb: Vec<usize> = groups_of(b)
        .into_iter()
        .filter(|g| !ga.contains(g))
        .collect();
    if ga.is_empty() || gb.is_empty() {
        out.notes.push(
            "The end minima are conformers of the species of the start (or have no species): no \
             transition path theory between species."
                .to_string(),
        );
        return;
    }
    let t = match tpt(&lumped, &ga, &gb) {
        Ok(t) => t,
        Err(e) => {
            out.notes
                .push(format!("Transition path theory between species: {e}"));
            return;
        }
    };
    // (The edges of the part keep the numbers of the links of the page.)
    let links: Vec<usize> = lumped.edges.iter().map(|e| e.link).collect();
    let to_species = |p: Path| Path {
        states: p.states.iter().map(|&g| list[g]).collect(),
        edges: p.edges.iter().map(|&e| links[e]).collect(),
        value: p.value,
    };
    let flux_paths: Vec<Path> = pathways(&lumped, &t, o.tpt_paths)
        .into_iter()
        .map(to_species)
        .collect();
    let ranked: Vec<Path> = ranked_paths(&lumped, &t, o.tpt_paths)
        .into_iter()
        .map(to_species)
        .collect();
    // The span of a path of species on their most stable conformers.
    let lowest_of: BTreeMap<usize, usize> = list
        .iter()
        .enumerate()
        .map(|(g, &k)| (k, lowest[g]))
        .collect();
    let spans = ranked
        .iter()
        .map(|p| {
            let on_minima = Path {
                states: p.states.iter().map(|k| lowest_of[k]).collect(),
                edges: p.edges.clone(),
                value: p.value,
            };
            span_of(out, &on_minima)
        })
        .collect();
    out.species_reaction = Some(SpeciesReaction {
        species: list,
        lowest,
        edge_links: links,
        edge_counts: from.iter().map(Vec::len).collect(),
        tpt: t,
        pathways: flux_paths,
        ranked,
        spans,
    });
}

/// The energetic span of the path `p` (minima and links of the page) on the axis.
fn span_of(a: &Analysis, p: &Path) -> Option<EnergeticSpan> {
    let minima: Vec<f64> = p.states.iter().map(|&i| a.energies[i]).collect();
    let tops: Vec<f64> = p
        .edges
        .iter()
        .zip(p.states.windows(2))
        .map(|(&k, w)| a.tops[k].max(a.energies[w[0]]).max(a.energies[w[1]]))
        .collect();
    energetic_span(&minima, &tops, a.kt).ok()
}

/// The populations at `time` from the start (its minima in proportion to their weights) and
/// the degrees of rate control of the population of the end set, by the kinetics of
/// [`crate::kinetics`] (Eyring, the clamp `consistent`): of the whole part of the network up
/// to `drc_most` minima, of the minima of the pathways above.
fn products(
    view: &View<'_>,
    a: &Analysis,
    r: &Reaction,
    time: f64,
) -> crate::error::MoptResult<Products> {
    let most = view.options.drc_most.max(2);
    let whole = r.states.len() <= most;
    let keep: Vec<usize> = if whole {
        r.states.clone()
    } else {
        let mut s: BTreeSet<usize> = r.a.iter().chain(&r.b).copied().collect();
        for p in &r.pathways {
            s.extend(p.states.iter().copied());
        }
        for p in &r.ranked {
            s.extend(p.states.iter().copied());
        }
        s.into_iter().collect()
    };
    let index: BTreeMap<usize, usize> = keep.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    // The energies to Hartree (the values of plain variables as kcal/mol).
    let factor = match view.options.unit.label() {
        "kJ/mol" => Units::HARTREE_TO_KJ_MOL,
        "eV" => Units::HARTREE_TO_EV,
        "Hartree" => 1.0,
        _ => Units::HARTREE_TO_KCAL_MOL,
    };
    let mut net = KineticNetwork::default();
    for &i in &keep {
        net.states.push(KineticState::with_energy(
            i,
            &view.label_of(view.minima[i]),
            a.energies[i] / factor,
        ));
    }
    let mut links = Vec::new();
    for &k in &r.edge_links {
        let l = &view.links[k];
        let (Some(&x), Some(&y)) = (
            view.index(l.ends[0]).and_then(|i| index.get(&i)),
            view.index(l.ends[1]).and_then(|i| index.get(&i)),
        ) else {
            continue;
        };
        if x == y || !a.tops[k].is_finite() {
            continue;
        }
        net.bottlenecks.push(Bottleneck::saddle(
            k,
            &view.label_of(l.node),
            [x, y],
            a.tops[k] / factor,
        ));
        links.push(k);
    }
    let conditions = Conditions {
        temperature: view.options.temperature,
        clamp: Clamp::Consistent,
        ..Conditions::default()
    };
    let rates = RateSet::assemble(&net, &Eyring, &[], &conditions)?;
    let n = rates.states.len();
    let mut p0 = vec![0.0; n];
    let weights: Vec<f64> = r.a.iter().map(|&i| (-a.energies[i] / a.kt).exp()).collect();
    let total: f64 = weights.iter().sum();
    for (&i, w) in r.a.iter().zip(&weights) {
        if let Some(g) = index.get(&i).and_then(|&k| rates.index_of(k)) {
            p0[g] += w / total;
        }
    }
    let k = rates.generator()?.rates().matrix();
    let p = crate::kinetics::solve::mat_vec(&crate::kinetics::expm::expm_metzler(&k, time)?, &p0);
    let targets: Vec<usize> =
        r.b.iter()
            .filter_map(|i| index.get(i).and_then(|&k| rates.index_of(k)))
            .collect();
    let control = crate::kinetics::sensitivity::rate_control_of(&rates, &p0, time, &targets)?;
    Ok(Products {
        states: rates.states.iter().map(|&s| keep[s]).collect(),
        populations: p,
        whole,
        value: control.value,
        links: rates
            .steps
            .iter()
            .zip(&control.steps)
            .map(|(s, &x)| (links[s.bottleneck], x))
            .collect(),
        minima: rates
            .states
            .iter()
            .zip(&control.states)
            .map(|(&s, &x)| (keep[s], x))
            .collect(),
        time_scaling: control.time_scaling,
    })
}

/// The maps besides classical scaling.
fn maps(view: &View<'_>, out: &mut Analysis, seconds: &mut Vec<(&'static str, f64)>) {
    let o = &view.options;
    if o.maps.is_empty() {
        return;
    }
    let ids: Vec<usize> = view.shown().collect();
    let n = ids.len();
    if n < 4 {
        out.map_notes
            .push("fewer than four structures: only classical scaling".to_string());
        return;
    }
    if n > o.maps_most {
        out.map_notes.push(format!(
            "{n} structures, more than maps_most = {}: only classical scaling (exact t-SNE is \
             O(n^2) per step; -report_opt maps_most=N)",
            o.maps_most
        ));
        return;
    }
    let systems: Vec<&crate::workflow::mapper::Configuration> = ids
        .iter()
        .filter_map(|&id| view.network.node(id).ok().map(|n| &n.system))
        .collect();
    if systems.len() != n {
        return;
    }
    let start = Instant::now();
    let distances = match &view.distances {
        Some(d) if d.nrows() == n => d.clone(),
        _ => match point_distances(&systems) {
            Ok(d) => d,
            Err(e) => {
                out.map_notes.push(format!("the distances: {e}"));
                return;
            }
        },
    };
    let coordinates = match &view.coordinates {
        Some(c) if c.nrows() == n => Ok(c.clone()),
        _ => classical_mds(&distances, 10).map(|e| e.coordinates),
    };
    seconds.push(("distances", start.elapsed().as_secs_f64()));
    let want = |name: &str| o.maps.iter().any(|m| m == name);
    if want("pca") {
        let start = Instant::now();
        let data = if systems.iter().all(|s| s.structure().is_some()) {
            let owned: Vec<_> = systems
                .iter()
                .filter_map(|s| s.structure().cloned())
                .collect();
            cartesian_variables(&owned).map(|v| v.values)
        } else {
            let k = systems.first().map_or(0, |s| s.flat().nrows());
            Ok(Mat::from_fn(n, k, |i, c| systems[i].flat()[c]))
        };
        match data.and_then(|d| principal_components(&d, false, 2)) {
            Ok(pc) => {
                let places = (0..n)
                    .map(|i| {
                        [
                            pc.scores[(i, 0)],
                            if pc.scores.ncols() > 1 {
                                pc.scores[(i, 1)]
                            } else {
                                0.0
                            },
                        ]
                    })
                    .collect();
                out.maps.push(("pca", places, pc.contributions.clone()));
            }
            Err(e) => out.map_notes.push(format!("principal components: {e}")),
        }
        seconds.push(("pca", start.elapsed().as_secs_f64()));
    }
    if want("tsne") {
        let start = Instant::now();
        let s = tsne::TsneSettings {
            seed: o.seed,
            ..tsne::TsneSettings::default()
        };
        match tsne::tsne(&distances, &s) {
            Ok(y) => out.maps.push(("tsne", y, Vec::new())),
            Err(e) => out.map_notes.push(format!("t-SNE: {e}")),
        }
        seconds.push(("tsne", start.elapsed().as_secs_f64()));
    }
    match &coordinates {
        Ok(c) => {
            if want("umap") {
                let start = Instant::now();
                let begin: Vec<[f64; 2]> = (0..n)
                    .map(|i| [c[(i, 0)], if c.ncols() > 1 { c[(i, 1)] } else { 0.0 }])
                    .collect();
                let s = umap::UmapSettings {
                    seed: o.seed,
                    ..umap::UmapSettings::default()
                };
                match umap::umap(&distances, &begin, &s) {
                    Ok(y) => out.maps.push(("umap", y, Vec::new())),
                    Err(e) => out.map_notes.push(format!("UMAP: {e}")),
                }
                seconds.push(("umap", start.elapsed().as_secs_f64()));
            }
            if want("gtm") {
                let start = Instant::now();
                match gtm::gtm(c, &gtm::GtmSettings::default()) {
                    Ok(y) => out.maps.push(("gtm", y, Vec::new())),
                    Err(e) => out.map_notes.push(format!("GTM: {e}")),
                }
                seconds.push(("gtm", start.elapsed().as_secs_f64()));
            }
        }
        Err(e) => out
            .map_notes
            .push(format!("the principal coordinates for UMAP and GTM: {e}")),
    }
}

/// `v` with `digits` significant digits (`null` for what is not finite).
fn sig(v: f64, digits: usize) -> String {
    if !v.is_finite() {
        return "null".to_string();
    }
    if v == 0.0 {
        return "0".to_string();
    }
    format!("{:.*e}", digits.saturating_sub(1), v)
}

fn list(out: &mut String, values: impl Iterator<Item = String>) {
    out.push('[');
    for (k, v) in values.enumerate() {
        if k > 0 {
            out.push(',');
        }
        out.push_str(&v);
    }
    out.push(']');
}

fn merges(out: &mut String, m: &[Merge], digits: usize) {
    out.push_str("{\"h\":");
    list(out, m.iter().map(|x| number(x.height, digits)));
    out.push_str(",\"a\":");
    list(out, m.iter().map(|x| x.a.to_string()));
    out.push_str(",\"b\":");
    list(out, m.iter().map(|x| x.b.to_string()));
    out.push('}');
}

fn path_json(out: &mut String, paths: &[Path], spans: Option<&[Option<EnergeticSpan>]>) {
    out.push('[');
    for (k, p) in paths.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        out.push_str("{\"s\":");
        list(out, p.states.iter().map(usize::to_string));
        out.push_str(",\"l\":");
        list(out, p.edges.iter().map(usize::to_string));
        let _ = write!(out, ",\"v\":{}", sig(p.value, 12));
        if let Some(Some(s)) = spans.and_then(|s| s.get(k)) {
            let _ = write!(
                out,
                ",\"span\":{{\"e\":{},\"eff\":{},\"tdts\":{},\"tdi\":{},\"dg\":{}}}",
                sig(s.span, 10),
                sig(s.effective, 10),
                s.tdts,
                s.tdi,
                sig(s.reaction, 10)
            );
        }
        out.push('}');
    }
    out.push(']');
}

impl Analysis {
    /// The data of the analyses for the script of the page (a JSON object).
    pub fn json(&self, view: &View<'_>) -> String {
        let digits = view.options.unit.digits() + 2;
        let mut out = String::with_capacity(4096);
        let _ = write!(
            out,
            "{{\"axis\":\"{}\",\"kt\":{},\"ln_pre\":{},\"temperature\":{}",
            self.axis.key(),
            sig(self.kt, 15),
            sig(self.ln_prefactor, 15),
            sig(view.options.temperature, 15)
        );
        out.push_str(",\"notes\":");
        list(&mut out, self.notes.iter().map(|n| json_string(n)));
        out.push_str(",\"clusters\":{");
        for (k, (ax, top, bar)) in self.clusters.iter().enumerate() {
            if k > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{}\":{{\"top\":", ax.key());
            merges(&mut out, top, digits);
            out.push_str(",\"barrier\":");
            merges(&mut out, bar, digits);
            out.push('}');
        }
        out.push('}');
        if let Some(r) = &self.reaction {
            let t = &r.tpt;
            out.push_str(",\"tpt\":{\"states\":");
            list(&mut out, r.states.iter().map(usize::to_string));
            out.push_str(",\"a\":");
            list(&mut out, r.a.iter().map(usize::to_string));
            out.push_str(",\"b\":");
            list(&mut out, r.b.iter().map(usize::to_string));
            let _ = write!(out, ",\"rule\":{}", json_string(&r.rule));
            out.push_str(",\"forward\":");
            list(&mut out, t.forward.iter().map(|&v| sig(v, 12)));
            out.push_str(",\"backward\":");
            list(&mut out, t.backward.iter().map(|&v| sig(v, 12)));
            out.push_str(",\"edges\":");
            list(&mut out, r.edge_links.iter().map(usize::to_string));
            out.push_str(",\"lf\":");
            list(&mut out, t.ln_flux.iter().map(|f| sig(f[0], 13)));
            out.push_str(",\"lb\":");
            list(&mut out, t.ln_flux.iter().map(|f| sig(f[1], 13)));
            let _ = write!(
                out,
                ",\"ln_total\":{},\"rate\":{},\"rate_back\":{},\"last_in_a\":{}",
                sig(t.ln_total, 13),
                sig(t.rate, 12),
                sig(r.rate_back, 12),
                sig(t.last_in_a, 12)
            );
            out.push_str(",\"into_b\":");
            list(&mut out, t.into_b.iter().map(|&v| sig(v, 12)));
            out.push_str(",\"pathways\":");
            path_json(&mut out, &r.pathways, None);
            out.push_str(",\"ranked\":");
            path_json(&mut out, &r.ranked, Some(&r.spans));
            if let Some((time, why)) = &r.time {
                let _ = write!(
                    out,
                    ",\"time\":{},\"time_rule\":{}",
                    sig(*time, 6),
                    json_string(why)
                );
            }
            if let Some(p) = &r.products {
                out.push_str(",\"products\":{\"states\":");
                list(&mut out, p.states.iter().map(usize::to_string));
                out.push_str(",\"p\":");
                list(&mut out, p.populations.iter().map(|&v| sig(v, 6)));
                let _ = write!(
                    out,
                    ",\"whole\":{},\"value\":{},\"time_scaling\":{}",
                    p.whole,
                    sig(p.value, 6),
                    sig(p.time_scaling, 6)
                );
                out.push_str(",\"links\":");
                list(&mut out, p.links.iter().map(|x| x.0.to_string()));
                out.push_str(",\"xl\":");
                list(&mut out, p.links.iter().map(|x| sig(x.1, 5)));
                out.push_str(",\"minima\":");
                list(&mut out, p.minima.iter().map(|x| x.0.to_string()));
                out.push_str(",\"xm\":");
                list(&mut out, p.minima.iter().map(|x| sig(x.1, 5)));
                out.push('}');
            }
            out.push('}');
        }
        if let Some(r) = &self.species_reaction {
            let t = &r.tpt;
            out.push_str(",\"species_tpt\":{\"species\":");
            list(&mut out, r.species.iter().map(usize::to_string));
            out.push_str(",\"lowest\":");
            list(&mut out, r.lowest.iter().map(usize::to_string));
            out.push_str(",\"a\":");
            list(&mut out, t.a.iter().map(|&g| r.species[g].to_string()));
            out.push_str(",\"b\":");
            list(&mut out, t.b.iter().map(|&g| r.species[g].to_string()));
            out.push_str(",\"edges\":");
            list(&mut out, r.edge_links.iter().map(usize::to_string));
            out.push_str(",\"counts\":");
            list(&mut out, r.edge_counts.iter().map(usize::to_string));
            out.push_str(",\"forward\":");
            list(&mut out, t.forward.iter().map(|&v| sig(v, 12)));
            out.push_str(",\"lf\":");
            list(&mut out, t.ln_flux.iter().map(|f| sig(f[0], 13)));
            out.push_str(",\"lb\":");
            list(&mut out, t.ln_flux.iter().map(|f| sig(f[1], 13)));
            let _ = write!(
                out,
                ",\"ln_total\":{},\"rate\":{},\"last_in_a\":{}",
                sig(t.ln_total, 13),
                sig(t.rate, 12),
                sig(t.last_in_a, 12)
            );
            out.push_str(",\"into_b\":");
            list(&mut out, t.into_b.iter().map(|&v| sig(v, 12)));
            out.push_str(",\"pathways\":");
            path_json(&mut out, &r.pathways, None);
            out.push_str(",\"ranked\":");
            path_json(&mut out, &r.ranked, Some(&r.spans));
            out.push('}');
        }
        if let Some(s) = &self.spectral {
            out.push_str(",\"pcca\":{\"states\":");
            list(&mut out, s.states.iter().map(usize::to_string));
            out.push_str(",\"rates\":");
            list(&mut out, s.modes.rates.iter().map(|&v| sig(v, 8)));
            let _ = write!(
                out,
                ",\"sets\":{},\"proposed\":{},\"gap\":{},\"converged\":{},\"steps\":{}",
                s.sets,
                s.proposed,
                sig(s.gap, 6),
                s.modes.converged,
                s.modes.steps
            );
            out.push_str(",\"doubts\":");
            list(&mut out, s.doubts().iter().map(|d| json_string(d)));
            if let Some(p) = &s.pcca {
                let m = p.memberships.ncols();
                out.push_str(",\"chi\":");
                list(
                    &mut out,
                    (0..p.memberships.nrows())
                        .flat_map(|i| (0..m).map(move |j| (i, j)))
                        .map(|(i, j)| number(p.memberships[(i, j)], 4)),
                );
                let _ = write!(out, ",\"crisp\":{}", number(p.crispness, 6));
                out.push_str(",\"occupation\":");
                list(&mut out, p.occupation.iter().map(|&v| sig(v, 6)));
                out.push_str(",\"coarse\":");
                list(
                    &mut out,
                    (0..m)
                        .flat_map(|i| (0..m).map(move |j| (i, j)))
                        .map(|(i, j)| sig(p.coarse[(i, j)], 6)),
                );
            }
            out.push('}');
        }
        out.push_str(",\"maps\":{");
        for (k, (name, places, shares)) in self.maps.iter().enumerate() {
            if k > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"{name}\":{{\"x\":");
            list(&mut out, places.iter().map(|p| sig(p[0], 5)));
            out.push_str(",\"y\":");
            list(&mut out, places.iter().map(|p| sig(p[1], 5)));
            if !shares.is_empty() {
                out.push_str(",\"share\":");
                list(&mut out, shares.iter().map(|&v| number(v, 4)));
            }
            out.push('}');
        }
        out.push_str("},\"map_notes\":");
        list(&mut out, self.map_notes.iter().map(|n| json_string(n)));
        out.push('}');
        out
    }
}

fn labels(view: &View<'_>, minima: &[usize], most: usize) -> String {
    let mut out: Vec<String> = minima
        .iter()
        .take(most)
        .map(|&i| view.label_of(view.minima[i]))
        .collect();
    if minima.len() > most {
        out.push(format!("and {} more", minima.len() - most));
    }
    out.join(", ")
}

/// A path as `EQ0 –TS3→ EQ4 –TS7→ EQ9`.
fn path_text(view: &View<'_>, p: &Path) -> String {
    let mut s = view.label_of(view.minima[p.states[0]]);
    for (k, &i) in p.edges.iter().zip(&p.states[1..]) {
        let _ = write!(
            s,
            " –{}→ {}",
            view.label_of(view.links[*k].node),
            view.label_of(view.minima[i])
        );
    }
    escape(&s)
}

fn percent(p: f64) -> String {
    if p >= 1e-3 {
        format!("{:.1} %", 100.0 * p)
    } else if p > 0.0 {
        format!("{:.1e} %", 100.0 * p)
    } else {
        "0 %".to_string()
    }
}

/// The section of the analyses (tables for pages read without scripts, and what the script
/// fills).
pub fn section(view: &View<'_>, a: &Analysis) -> String {
    let unit = view.options.unit.label();
    let axis_words = match a.axis {
        Axis::Free => "the free energies of the nodes",
        Axis::Electronic => "the energies of the nodes",
    };
    let mut html = format!(
        "<section class=\"card glass\" id=\"analysis\"><h2>Network analysis</h2><p \
         class=\"note\">Kinetics of the minima shown with the rate constants of Eyring from {axis_words} \
         (as the page has them, in {unit}) at {} K, every transition state or crossing point no \
         lower than either of its minima, parallel links adding up (the model of \
         <code>run_kinetics</code> with <code>eyring</code> and the clamp \
         <code>consistent</code>). The script of the page computes the same again for another \
         start and end, another surface of energies, or another temperature; \
         <code>window.moptReport.checkKinetics()</code> in the console of the browser compares \
         its numbers for the default start and end with those of mopt-rs.</p>",
        number(view.options.temperature, 2)
    );
    for n in &a.notes {
        let _ = write!(html, "<p class=\"note\">{}</p>", escape(n));
    }
    html.push_str(
        "<h3>From start to end: transition path theory</h3><div class=\"pathbar needs-js\">\
         <label>Start <input type=\"text\" id=\"tpt-start\" size=\"16\" placeholder=\"EQ0\" \
         aria-label=\"Start minima\"></label><label>End <input type=\"text\" id=\"tpt-end\" \
         size=\"22\" placeholder=\"EQ12, EQ30\" aria-label=\"End minima\"></label><label>Paths \
         <select id=\"tpt-count\" aria-label=\"Paths listed\"><option>5</option><option \
         selected>10</option><option>20</option></select></label><label>T (K) <input \
         type=\"text\" id=\"tpt-temperature\" size=\"7\" aria-label=\"Temperature (K)\"></label>\
         <button type=\"button\" class=\"dl\" id=\"tpt-compute\">Compute</button><button \
         type=\"button\" class=\"dl\" id=\"tpt-default\">The default</button></div>",
    );
    html.push_str("<div id=\"tpt-result\">");
    match &a.reaction {
        Some(r) => html.push_str(&reaction_tables(view, a, r)),
        None => html.push_str("<p class=\"note\">No transition path theory (see the notes).</p>"),
    }
    if let Some(s) = &a.species_reaction {
        html.push_str(&species_tables(view, a, s));
    }
    html.push_str("</div>");
    html.push_str("<h3>Metastable sets: slow relaxations and PCCA+</h3><div id=\"pcca-result\">");
    match &a.spectral {
        Some(s) => html.push_str(&spectral_tables(view, s)),
        None => html.push_str("<p class=\"note\">No metastable sets (see the notes).</p>"),
    }
    html.push_str("</div>");
    html.push_str(
        "<h3>Clusters by barriers</h3><p class=\"note\">The minima joined by links at or below a \
         threshold form one cluster (single linkage: the superbasins of the disconnectivity graph \
         when the threshold is the energy of the transition states, the minima that \
         interconvert over barriers no higher than it when it is the barrier from the higher \
         minimum). \u{201c}Colour\u{201d} above the figures colours the map and the graph by \
         them, with the threshold on a slider.</p><p class=\"note no-js-only\">The \
         clusters need scripts.</p></section>",
    );
    html
}

/// A species as the page names it: `S3 (EQ5)`, its number and its most stable conformer.
fn species_name(view: &View<'_>, s: &SpeciesReaction, k: usize) -> String {
    let at = s.species.iter().position(|&x| x == k);
    let lowest = at
        .and_then(|g| s.lowest.get(g))
        .filter(|&&i| i < view.minima.len())
        .map_or(String::new(), |&i| {
            format!(" ({})", view.label_of(view.minima[i]))
        });
    format!("S{}{lowest}", k + 1)
}

/// A path of species: `S1 (EQ0) –TS3→ S4 (EQ7)`, with the number of transition states where a
/// step sums several.
fn species_path_text(view: &View<'_>, s: &SpeciesReaction, p: &Path) -> String {
    let mut text = species_name(view, s, p.states[0]);
    for (&l, &k) in p.edges.iter().zip(&p.states[1..]) {
        let count = s
            .edge_links
            .iter()
            .position(|&x| x == l)
            .and_then(|e| s.edge_counts.get(e))
            .copied()
            .unwrap_or(1);
        let more = if count > 1 {
            format!(" +{}", count - 1)
        } else {
            String::new()
        };
        let _ = write!(
            text,
            " –{}{more}→ {}",
            view.label_of(view.links[l].node),
            species_name(view, s, k)
        );
    }
    escape(&text)
}

/// The tables of transition path theory between chemical species.
fn species_tables(view: &View<'_>, a: &Analysis, s: &SpeciesReaction) -> String {
    let t = &s.tpt;
    let species = view.species();
    let unit = view.options.unit.label();
    let total = t.total();
    let named = |gs: &[usize]| {
        gs.iter()
            .map(|&g| species_name(view, s, s.species[g]))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut html = format!(
        "<h4>Between chemical species</h4><p class=\"note\">The same network with the conformers \
         of every species at equilibrium among themselves (they are taken to change into each \
         other quickly): the weight of a species is the sum of those of its conformers, and the \
         flux between two species the sum of those of every transition state that joins \
         conformers of them (named by the lowest, +n more). A species is named by its most \
         stable conformer.</p><p>Start: {}. End: {}. Rate <i>k</i><sub>AB</sub> = {} s⁻¹; \
         reactive flux {} s⁻¹; {} species and {} links between species.</p>",
        escape(&named(&t.a)),
        escape(&named(&t.b)),
        sig(t.rate, 4),
        sig(total, 4),
        s.species.len(),
        s.edge_links.len()
    );
    html.push_str(
        "<div class=\"table-wrap\"><table><thead><tr><th>species</th><th>most stable \
         conformer</th><th>SMILES</th></tr></thead><tbody>",
    );
    for (g, &k) in s.species.iter().enumerate().take(60) {
        let lowest =
            s.lowest
                .get(g)
                .filter(|&&i| i < view.minima.len())
                .map_or(String::new(), |&i| {
                    format!(
                        "{} ({} {unit})",
                        view.label_of(view.minima[i]),
                        number(a.energies[i], view.options.unit.digits())
                    )
                });
        let _ = write!(
            html,
            "<tr><td>S{}</td><td>{}</td><td><code>{}</code></td></tr>",
            k + 1,
            escape(&lowest),
            escape(species.get(k).map_or("", |x| x.smiles.as_str()))
        );
    }
    html.push_str(
        "</tbody></table></div><h4>Pathways of the net flux between species</h4><div \
         class=\"table-wrap\"><table><thead><tr><th>#</th><th>pathway</th><th>flux \
         (s⁻¹)</th><th>share</th></tr></thead><tbody>",
    );
    for (q, p) in s.pathways.iter().enumerate() {
        let _ = write!(
            html,
            "<tr><td>{}</td><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
            q + 1,
            species_path_text(view, s, p),
            sig(p.value, 4),
            percent(if total > 0.0 { p.value / total } else { 0.0 })
        );
    }
    let _ = write!(
        html,
        "</tbody></table></div><h4>Most probable paths between species</h4><div \
         class=\"table-wrap\"><table><thead><tr><th>#</th><th>path</th><th>probability</th>\
         <th>energetic span ({unit})</th></tr></thead><tbody>"
    );
    for (q, (p, span)) in s.ranked.iter().zip(&s.spans).enumerate() {
        let _ = write!(
            html,
            "<tr><td>{}</td><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
            q + 1,
            species_path_text(view, s, p),
            percent(p.value),
            span.as_ref().map_or("—".to_string(), |x| number(
                x.span,
                view.options.unit.digits()
            ))
        );
    }
    html.push_str(
        "</tbody></table></div><p class=\"note\">The energetic span of a path of species is \
         that of its profile on the most stable conformer of every species and the lowest \
         transition state of every step.</p>",
    );
    html
}

fn reaction_tables(view: &View<'_>, a: &Analysis, r: &Reaction) -> String {
    let t = &r.tpt;
    let unit = view.options.unit.label();
    let total = t.total();
    let mut html = format!(
        "<p>Start: {}. End: {} ({} {}). The sets: {}.</p><p>Rate <i>k</i><sub>AB</sub> = \
         {} s⁻¹ (mean time {} s); reactive flux {} s⁻¹; {} of the population came from the \
         start last. The network: {} minima and {} links.</p>",
        escape(&labels(view, &r.a, 8)),
        escape(&labels(view, &r.b, 8)),
        r.b.len(),
        if r.b.len() == 1 { "minimum" } else { "minima" },
        escape(&r.rule),
        sig(t.rate, 4),
        sig(1.0 / t.rate, 4),
        sig(total, 4),
        percent(t.last_in_a),
        r.states.len(),
        r.edge_links.len()
    );
    // Selectivity by species (or by minimum).
    let species = view.species();
    let of: BTreeMap<usize, usize> = species
        .iter()
        .enumerate()
        .flat_map(|(k, s)| s.members.iter().map(move |&i| (i, k)))
        .collect();
    let mut shares: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    let population: BTreeMap<usize, f64> = r
        .products
        .as_ref()
        .map(|p| {
            p.states
                .iter()
                .copied()
                .zip(p.populations.iter().copied())
                .collect()
        })
        .unwrap_or_default();
    let name_of = |i: usize| match of.get(&i) {
        Some(&s) => format!("S{} {}", s + 1, species[s].smiles),
        None => view.label_of(view.minima[i]),
    };
    for (k, &i) in r.b.iter().enumerate() {
        let e = shares.entry(name_of(i)).or_insert((0.0, 0.0));
        e.0 += t.into_b.get(k).copied().unwrap_or(0.0);
        e.1 += population.get(&i).copied().unwrap_or(0.0);
    }
    // The pathways that end in every end (those that carry its products).
    let mut ways: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (q, p) in r.pathways.iter().enumerate() {
        if let Some(&end) = p.states.last() {
            ways.entry(name_of(end))
                .or_default()
                .push((q + 1).to_string());
        }
    }
    let mut rows: Vec<(String, f64, f64)> =
        shares.into_iter().map(|(k, v)| (k, v.0, v.1)).collect();
    rows.sort_by(|p, q| q.1.total_cmp(&p.1));
    let time = r.time.as_ref().map_or(String::new(), |(t, why)| {
        format!(" ({} s: {})", sig(*t, 3), escape(why))
    });
    html.push_str(
        "<h4>Selectivity</h4><div class=\"table-wrap\"><table><thead><tr><th>end</th><th>share \
         of the reactive flux</th>",
    );
    if r.products.is_some() {
        let _ = write!(html, "<th>population at the time{time}</th>");
    }
    html.push_str("<th>pathways into it (#, the widest first)</th></tr></thead><tbody>");
    for (name, f, p) in rows.iter().take(30) {
        let into = ways.get(name).map_or_else(
            || "—".to_string(),
            |w| w.iter().take(6).cloned().collect::<Vec<_>>().join(", "),
        );
        let _ = write!(
            html,
            "<tr><td><code>{}</code></td><td class=\"num\">{}</td>{}<td>{into}</td></tr>",
            escape(name),
            percent(if total > 0.0 { f / total } else { 0.0 }),
            if r.products.is_some() {
                format!("<td class=\"num\">{}</td>", percent(*p))
            } else {
                String::new()
            }
        );
    }
    html.push_str("</tbody></table></div>");
    // The pathways and the ranked paths.
    html.push_str(
        "<h4>Pathways of the net flux</h4><div class=\"table-wrap\"><table><thead><tr><th>#</th>\
         <th>pathway</th><th>flux (s⁻¹)</th><th>share</th></tr></thead><tbody>",
    );
    for (k, p) in r.pathways.iter().enumerate() {
        let _ = write!(
            html,
            "<tr><td>{}</td><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
            k + 1,
            path_text(view, p),
            sig(p.value, 4),
            percent(if total > 0.0 { p.value / total } else { 0.0 })
        );
    }
    let _ = write!(
        html,
        "</tbody></table></div><h4>Most probable paths</h4><div class=\"table-wrap\"><table>\
         <thead><tr><th>#</th><th>path</th><th>probability</th><th>energetic span ({unit})</th>\
         <th>TDTS</th><th>TDI</th></tr></thead><tbody>"
    );
    for (k, (p, s)) in r.ranked.iter().zip(&r.spans).enumerate() {
        let (span, tdts, tdi) = match s {
            Some(s) => (
                number(s.span, view.options.unit.digits()),
                p.edges
                    .get(s.tdts)
                    .map_or(String::new(), |&l| view.label_of(view.links[l].node)),
                p.states
                    .get(s.tdi)
                    .map_or(String::new(), |&i| view.label_of(view.minima[i])),
            ),
            None => ("—".to_string(), String::new(), String::new()),
        };
        let _ = write!(
            html,
            "<tr><td>{}</td><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{span}</td>\
             <td>{tdts}</td><td>{tdi}</td></tr>",
            k + 1,
            path_text(view, p),
            percent(p.value)
        );
    }
    html.push_str(
        "</tbody></table></div><p class=\"note\">A pathway is the widest path of what is left of \
         the net reactive flux, which it then carries off (Metzner, Schütte and Vanden-Eijnden \
         2009); the probability of a path is that of the reactive trajectories, which leave the \
         start by a link in proportion to its reactive flux and go on from a minimum in \
         proportion to the reactive fluxes out of it (paths without loops, by Yen's method). \
         The energetic span (Kozuch and Shaik 2011) takes a path as one turn of a cycle that ends \
         its reaction energy lower: the TOF-determining transition state (TDTS) and \
         intermediate (TDI) give it.</p>",
    );
    if let Some(p) = &r.products {
        let mut controls: Vec<(String, f64)> = p
            .links
            .iter()
            .map(|&(k, x)| (view.label_of(view.links[k].node), x))
            .chain(
                p.minima
                    .iter()
                    .map(|&(i, x)| (view.label_of(view.minima[i]), x)),
            )
            .collect();
        controls.sort_by(|x, y| y.1.abs().total_cmp(&x.1.abs()));
        let _ = write!(
            html,
            "<h4>Rate control at the time{time}</h4><p>The end set holds {} of the population \
             (from the start in proportion to the weights of its minima; the kinetics of {}). \
             The degree of rate control of a transition state is <i>d</i> ln <i>p</i><sub>B</sub> / \
             <i>d</i>(−<i>G</i><sub>TS</sub> / <i>RT</i>), of a minimum the same of its own energy \
             (Campbell); those of the transition states sum to {}.</p><div class=\"table-wrap\">\
             <table><thead><tr><th>node</th><th>degree of rate control</th></tr></thead><tbody>",
            percent(p.value),
            if p.whole {
                "the whole part of the network".to_string()
            } else {
                format!(
                    "the {} minima of the paths (more than drc_most minima)",
                    p.states.len()
                )
            },
            number(p.time_scaling, 3)
        );
        for (name, x) in controls.iter().take(12) {
            let _ = write!(
                html,
                "<tr><td>{}</td><td class=\"num\">{}</td></tr>",
                escape(name),
                number(*x, 4)
            );
        }
        html.push_str("</tbody></table></div>");
    }
    let _ = a;
    html
}

fn spectral_tables(view: &View<'_>, s: &Spectral) -> String {
    let mut html = format!(
        "<p>The {} slowest relaxations of the {} minima of the part of the start (inverse \
         iteration with subtraction-free solves); the largest gap, between rates {} and {}, \
         proposes {} set(s) (ratio {}){}.</p><div class=\"table-wrap\"><table><thead><tr>\
         <th>k</th><th>rate (s⁻¹)</th><th>time (s)</th><th>ratio to the one before</th></tr>\
         </thead><tbody>",
        s.modes.rates.len(),
        s.states.len(),
        s.proposed.saturating_sub(1),
        s.proposed,
        s.proposed,
        sig(s.gap, 3),
        if s.sets == s.proposed {
            String::new()
        } else {
            format!("; {} are taken (pcca_sets)", s.sets)
        }
    );
    for (k, &mu) in s.modes.rates.iter().enumerate() {
        let ratio = if k > 0 && s.modes.rates[k - 1] > 0.0 {
            sig(mu / s.modes.rates[k - 1], 3)
        } else {
            "—".to_string()
        };
        let _ = write!(
            html,
            "<tr><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td \
             class=\"num\">{ratio}</td></tr>",
            k + 1,
            sig(mu, 4),
            sig(1.0 / mu, 4)
        );
    }
    html.push_str("</tbody></table></div>");
    if let Some(p) = &s.pcca {
        let m = p.memberships.ncols();
        let _ = write!(
            html,
            "<p>PCCA+ of {m} sets: crispness {} (1: every minimum wholly in one set).</p><div \
             class=\"table-wrap\"><table><thead><tr><th>set</th><th>occupation</th><th>minima \
             (mostly in it)</th>",
            number(p.crispness, 3)
        );
        let doubts = s.doubts();
        if !doubts.is_empty() {
            let note = format!(
                "<p class=\"warn\" data-pcca-doubts>These sets are not metastable states: {}. Take \
                 them as a grouping of the minima, and the rates between them as no more than \
                 that.</p>",
                escape(&doubts.join("; "))
            );
            let at = html.rfind("<p>PCCA+").unwrap_or(html.len());
            html.insert_str(at, &note);
        }
        for j in 0..m {
            let _ = write!(html, "<th>rate to {} (s⁻¹)</th>", j + 1);
        }
        html.push_str("</tr></thead><tbody>");
        for (j, &occupied) in p.occupation.iter().enumerate().take(m) {
            let members: Vec<usize> = (0..s.states.len())
                .filter(|&i| (0..m).all(|q| p.memberships[(i, q)] <= p.memberships[(i, j)]))
                .map(|i| s.states[i])
                .collect();
            let _ = write!(
                html,
                "<tr><td>{}</td><td class=\"num\">{}</td><td>{} ({})</td>",
                j + 1,
                percent(occupied),
                escape(&labels(view, &members, 6)),
                members.len()
            );
            for q in 0..m {
                let _ = write!(
                    html,
                    "<td class=\"num\">{}</td>",
                    if q == j {
                        "—".to_string()
                    } else {
                        sig(p.coarse[(j, q)], 3)
                    }
                );
            }
            html.push_str("</tr>");
        }
        html.push_str(
            "</tbody></table></div><p class=\"note\">The memberships are a linear \
             transformation of the slowest functions that is never negative and sums to one at \
             every minimum, as crisp as it can be (Röblitz and Weber 2013); the rates between the \
             sets are those of the coarse-grained generator. \u{201c}Colour\u{201d} above the \
             figures colours the map and the graph by the sets.</p>",
        );
    }
    html
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn spectral(rates: &[f64], crispness: f64, coarse: [[f64; 2]; 2]) -> Spectral {
        Spectral {
            states: vec![0, 1, 2, 3],
            modes: SlowModes {
                rates: rates.to_vec(),
                vectors: Mat::zeros(4, 3),
                pi: vec![0.25; 4],
                steps: 1,
                converged: true,
            },
            sets: 2,
            proposed: 2,
            gap: rates[1] / rates[0],
            pcca: Some(Pcca {
                memberships: Mat::from_fn(4, 2, |i, k| f64::from(u8::from(i / 2 == k))),
                crispness,
                occupation: vec![0.5, 0.5],
                coarse: Mat::from_fn(2, 2, |i, j| coarse[i][j]),
                negative: 0.0,
            }),
        }
    }

    #[test]
    fn sets_without_a_gap_crisp_memberships_or_rates_of_their_own_are_doubted() {
        let good = [[-1.0, 1.0], [1.0, -1.0]];
        assert!(spectral(&[1.0, 1e3], 0.98, good).doubts().is_empty());
        // The zero of a rounding error is no negative rate.
        let zero = [[-1.0, 1.0], [-1e-9, 1e-9]];
        assert!(spectral(&[1.0, 1e3], 0.98, zero).doubts().is_empty());
        for (rates, crispness, coarse, word) in [
            ([1.0, 3.0], 0.98, good, "only 3 times as fast"),
            ([1.0, 1e3], 0.6, good, "crispness 0.6"),
            ([1.0, 1e3], 0.98, [[0.5, -0.5], [1.0, -1.0]], "negative"),
        ] {
            let found = spectral(&rates, crispness, coarse).doubts();
            assert_eq!(found.len(), 1, "{found:?}");
            assert!(found[0].contains(word), "{found:?}");
        }
        let all = spectral(&[1.0, 2.0], 0.5, [[0.5, -0.5], [1.0, -1.0]]).doubts();
        assert_eq!(all.len(), 3, "{all:?}");
    }
}
