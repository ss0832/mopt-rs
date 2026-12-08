//! Transition path theory of a network with detailed balance between a set of start states
//! `A` and a set of end states `B` (P. Metzner, C. Schütte, E. Vanden-Eijnden, Multiscale
//! Model. Simul. 2009, 7, 1192, DOI 10.1137/070699500):
//!
//! - the forward committor `q+_i` (the probability to reach `B` before `A` from `i`) and the
//!   backward committor `q-_i` (to have come from `A` rather than `B`), each from one solve of
//!   the Laplacian of the fluxes with `A` and `B` held ([`super::GroundedLaplacian`]: both
//!   are sums of positive terms, so that committors of 1e-100 keep their digits);
//! - the reactive flux of every edge `f_ij = pi_i q-_i k_ij q+_j`, the net flux
//!   `f_ij - f_ji`, the total reactive flux `F` out of `A` (1/s, a share of the whole
//!   population), and the rate `k_AB = F / sum_i pi_i q-_i`;
//! - the reactive flux into every state of `B` (the branching of the reactions among the
//!   ends, their selectivity);
//! - the decomposition of the net flux into pathways (section 5 of Metzner et al.): the path
//!   from `A` to `B` whose smallest net flux is the largest (the widest path), that flux taken
//!   off every edge of it, again and again;
//! - the paths ranked by their probability: a reactive trajectory leaves `A` by the edge
//!   `a -> j` with the probability `f_aj / F` and goes on from `i` to `j` with `f_ij / sum_l
//!   f_il` (the jump chain of the reactive trajectories), so that the probability of a whole
//!   path is the product of these; the paths without loops are ranked by the algorithm of
//!   J. Y. Yen (Manage. Sci. 1971, 17, 712, DOI 10.1287/mnsc.17.11.712) on the lengths
//!   `-ln p` of the steps (as the most probable paths of D. A. Evans, D. J. Wales, J. Chem.
//!   Phys. 2004, 121, 1080, DOI 10.1063/1.1759317, with the reactive jump chain in place of
//!   that of the whole network).
//!
//! Ties are broken by the numbers of the states and edges, so that the script of the report,
//! which computes the same for a part of the network chosen in the page, finds the same paths.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use super::{FluxNetwork, GroundedLaplacian, LN_FLOOR};
use crate::error::{MoptError, MoptResult};
use crate::math::stable::log_sum_exp;

/// What transition path theory gives for `A` and `B`.
#[derive(Debug, Clone, PartialEq)]
pub struct Tpt {
    /// The start states (sorted).
    pub a: Vec<usize>,
    /// The end states (sorted).
    pub b: Vec<usize>,
    /// `q+` of every state (0 in `A`, 1 in `B`; NaN where nothing joins the state to either).
    pub forward: Vec<f64>,
    /// `q-` of every state (1 in `A`, 0 in `B`).
    pub backward: Vec<f64>,
    /// The stationary distribution.
    pub pi: Vec<f64>,
    /// `ln` of the reactive flux of every edge, `[a -> b, b -> a]` (`-inf`: none).
    pub ln_flux: Vec<[f64; 2]>,
    /// `ln(F_e / Z)`, the equilibrium flux of every edge (`-inf` where it is left out), and
    /// its two states.
    pub ln_base: Vec<(f64, usize, usize)>,
    /// `ln F`, the total reactive flux out of `A` (1/s).
    pub ln_total: f64,
    /// `sum_i pi_i q-_i`: the share of the population that came from `A` last.
    pub last_in_a: f64,
    /// `k_AB = F / sum_i pi_i q-_i` (1/s).
    pub rate: f64,
    /// The reactive flux into every state of `B` (in the order of [`Tpt::b`]; 1/s).
    pub into_b: Vec<f64>,
}

impl Tpt {
    /// The total reactive flux `F` (1/s).
    pub fn total(&self) -> f64 {
        self.ln_total.exp()
    }

    /// The reactive flux of edge `e` in its direction `a -> b` (`forward`) or back.
    pub fn flux(&self, e: usize, forward: bool) -> f64 {
        self.ln_flux[e][usize::from(!forward)].exp()
    }

    /// The net flux of edge `e` from its state `a` to `b` (negative: from `b` to `a`), as a
    /// share of `F`: `(F_e / Z) (q-_a q+_b - q-_b q+_a) / F`, the difference taken of the
    /// committors themselves (closer to the digits of a small net flux of a link near
    /// equilibrium than the difference of the two fluxes), with `F_e / Z / F` kept as its
    /// logarithm so that a fast link does not overflow; where the products of the committors
    /// underflow, the difference of the two fluxes.
    pub fn net_share(&self, e: usize) -> f64 {
        let (base, a, b) = self.ln_base[e];
        let q = |v: f64| if v.is_finite() { v } else { 0.0 };
        let d = q(self.backward[a]) * q(self.forward[b]) - q(self.backward[b]) * q(self.forward[a]);
        if d != 0.0 && d.is_finite() {
            return d.signum() * (base - self.ln_total + d.abs().ln()).exp();
        }
        let [f, g] = self.ln_flux[e];
        (f - self.ln_total).exp() - (g - self.ln_total).exp()
    }
}

/// The role of a state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Start,
    End,
    Between,
}

fn roles(n: usize, a: &[usize], b: &[usize]) -> MoptResult<(Vec<Role>, Vec<usize>, Vec<usize>)> {
    let mut role = vec![Role::Between; n];
    let mut sa: Vec<usize> = a.to_vec();
    let mut sb: Vec<usize> = b.to_vec();
    sa.sort_unstable();
    sa.dedup();
    sb.sort_unstable();
    sb.dedup();
    if sa.is_empty() || sb.is_empty() {
        return Err(MoptError::config(
            "transition path theory needs a start set and an end set",
        ));
    }
    for &s in &sa {
        if s >= n {
            return Err(MoptError::config("a start state is not in the network"));
        }
        role[s] = Role::Start;
    }
    for &s in &sb {
        if s >= n {
            return Err(MoptError::config("an end state is not in the network"));
        }
        if role[s] == Role::Start {
            return Err(MoptError::config(
                "a state cannot be a start and an end at once",
            ));
        }
        role[s] = Role::End;
    }
    Ok((role, sa, sb))
}

/// `ln q` (`-inf` for 0 or what is not a number).
fn ln_of(q: f64) -> f64 {
    if q > 0.0 && q.is_finite() {
        q.ln()
    } else {
        f64::NEG_INFINITY
    }
}

/// Transition path theory of `net` from `a` to `b` (state indices).
pub fn tpt(net: &FluxNetwork, a: &[usize], b: &[usize]) -> MoptResult<Tpt> {
    let n = net.len();
    let (role, a, b) = roles(n, a, b)?;
    let top = net.ln_top();
    let kept: Vec<bool> = net
        .edges
        .iter()
        .map(|e| e.ln_flux - top >= LN_FLOOR)
        .collect();
    let weights: Vec<(usize, usize, f64)> = net
        .edges
        .iter()
        .zip(&kept)
        .filter(|(_, &k)| k)
        .map(|(e, _)| (e.a, e.b, (e.ln_flux - top).exp()))
        .collect();
    let grounded: Vec<bool> = role.iter().map(|r| *r != Role::Between).collect();
    let laplacian = GroundedLaplacian::new(n, &weights, &grounded);
    let mut to_b = vec![0.0; n];
    let mut to_a = vec![0.0; n];
    for &(x, y, w) in &weights {
        for (i, j) in [(x, y), (y, x)] {
            if role[i] == Role::Between {
                match role[j] {
                    Role::End => to_b[i] += w,
                    Role::Start => to_a[i] += w,
                    Role::Between => {}
                }
            }
        }
    }
    let mut forward = laplacian.solve(&to_b);
    let mut backward = laplacian.solve(&to_a);
    for i in 0..n {
        match role[i] {
            Role::Start => {
                forward[i] = 0.0;
                backward[i] = 1.0;
            }
            Role::End => {
                forward[i] = 1.0;
                backward[i] = 0.0;
            }
            Role::Between => {}
        }
    }
    let ln_z = net.ln_total();
    let pi: Vec<f64> = net.ln_pi.iter().map(|l| (l - ln_z).exp()).collect();
    let ln_flux: Vec<[f64; 2]> = net
        .edges
        .iter()
        .zip(&kept)
        .map(|(e, &k)| {
            if !k {
                return [f64::NEG_INFINITY; 2];
            }
            let base = e.ln_flux - ln_z;
            [
                base + ln_of(backward[e.a]) + ln_of(forward[e.b]),
                base + ln_of(backward[e.b]) + ln_of(forward[e.a]),
            ]
        })
        .collect();
    let mut out_of_a = Vec::new();
    let mut into: Vec<Vec<f64>> = vec![Vec::new(); n];
    for (e, f) in net.edges.iter().zip(&ln_flux) {
        if role[e.a] == Role::Start && role[e.b] != Role::Start {
            out_of_a.push(f[0]);
        }
        if role[e.b] == Role::Start && role[e.a] != Role::Start {
            out_of_a.push(f[1]);
        }
        if role[e.b] == Role::End && role[e.a] != Role::End {
            into[e.b].push(f[0]);
        }
        if role[e.a] == Role::End && role[e.b] != Role::End {
            into[e.a].push(f[1]);
        }
    }
    let ln_total = log_sum_exp(&out_of_a);
    let last_in_a: f64 = (0..n)
        .filter(|&i| backward[i].is_finite())
        .map(|i| pi[i] * backward[i])
        .sum();
    let total = ln_total.exp();
    let ln_base = net
        .edges
        .iter()
        .zip(&kept)
        .map(|(e, &k)| {
            let base = if k {
                e.ln_flux - ln_z
            } else {
                f64::NEG_INFINITY
            };
            (base, e.a, e.b)
        })
        .collect();
    Ok(Tpt {
        into_b: b.iter().map(|&s| log_sum_exp(&into[s]).exp()).collect(),
        a,
        b,
        forward,
        backward,
        pi,
        ln_flux,
        ln_base,
        ln_total,
        last_in_a,
        rate: if last_in_a > 0.0 {
            total / last_in_a
        } else {
            0.0
        },
    })
}

/// A path from `A` to `B`: its states, its edges (indices into [`FluxNetwork::edges`]), and its
/// flux (a pathway of the decomposition) or its probability (a ranked path).
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    /// The states, from a state of `A` to a state of `B`.
    pub states: Vec<usize>,
    /// The edges between them.
    pub edges: Vec<usize>,
    /// The net flux it carries (1/s; a pathway), or its probability (a ranked path).
    pub value: f64,
}

/// A key of the heap of the widest paths: the largest value first, then the lowest state.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Wide(f64, usize);

impl Eq for Wide {}

impl PartialOrd for Wide {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Wide {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(other.1.cmp(&self.1))
    }
}

/// A key of the heap of the shortest paths: the smallest value first, then the lowest state.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Near(f64, usize);

impl Eq for Near {}

impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Near {
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.total_cmp(&self.0).then(other.1.cmp(&self.1))
    }
}

/// The decomposition of the net reactive flux into at most `most` pathways, the widest first;
/// it stops where what is left of the flux is below `1e-9` of `F`.
pub fn pathways(net: &FluxNetwork, t: &Tpt, most: usize) -> Vec<Path> {
    let n = net.len();
    let mut role = vec![Role::Between; n];
    for &s in &t.a {
        role[s] = Role::Start;
    }
    for &s in &t.b {
        role[s] = Role::End;
    }
    // The arcs of the net flux: (from, to, edge, capacity as a share of F).
    let mut arcs: Vec<(usize, usize, usize, f64)> = Vec::new();
    for (k, e) in net.edges.iter().enumerate() {
        let c = t.net_share(k);
        if c > 0.0 {
            arcs.push((e.a, e.b, k, c));
        } else if c < 0.0 {
            arcs.push((e.b, e.a, k, -c));
        }
    }
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (m, arc) in arcs.iter().enumerate() {
        out[arc.0].push(m);
    }
    let mut found = Vec::new();
    let total = t.total();
    while found.len() < most {
        // The widest path: the capacity of the best way to every state.
        let mut width = vec![0.0_f64; n];
        let mut came = vec![usize::MAX; n];
        let mut done = vec![false; n];
        let mut heap = BinaryHeap::new();
        for &s in &t.a {
            width[s] = f64::INFINITY;
            heap.push(Wide(f64::INFINITY, s));
        }
        let mut end = None;
        while let Some(Wide(w, i)) = heap.pop() {
            if done[i] || w < width[i] {
                continue;
            }
            done[i] = true;
            if role[i] == Role::End {
                end = Some(i);
                break;
            }
            for &m in &out[i] {
                let (_, j, _, c) = arcs[m];
                if role[j] == Role::Start || done[j] || c.is_nan() || c <= 0.0 {
                    continue;
                }
                let v = w.min(c);
                if v > width[j] {
                    width[j] = v;
                    came[j] = m;
                    heap.push(Wide(v, j));
                }
            }
        }
        let Some(end) = end else {
            break;
        };
        let narrow = width[end];
        if narrow <= 1e-9 || !narrow.is_finite() {
            break;
        }
        let mut chain = Vec::new();
        let mut here = end;
        while came[here] != usize::MAX {
            let m = came[here];
            chain.push(m);
            here = arcs[m].0;
        }
        chain.reverse();
        for &m in &chain {
            let left = arcs[m].3 - narrow;
            arcs[m].3 = if left <= 1e-12 * narrow { 0.0 } else { left };
        }
        let mut states = vec![here];
        states.extend(chain.iter().map(|&m| arcs[m].1));
        found.push(Path {
            states,
            edges: chain.iter().map(|&m| arcs[m].2).collect(),
            value: narrow * total,
        });
    }
    found
}

/// The arcs of the reactive jump chain with a source before `A` and a sink after `B`.
struct Chain {
    /// `(from, to, -ln p, edge)`; the edge is `usize::MAX` for the arcs of the source and the
    /// sink.
    arcs: Vec<(usize, usize, f64, usize)>,
    /// The arcs out of every node.
    out: Vec<Vec<usize>>,
    source: usize,
    sink: usize,
}

impl Chain {
    fn of(net: &FluxNetwork, t: &Tpt) -> Self {
        let n = net.len();
        let (source, sink) = (n, n + 1);
        let mut role = vec![Role::Between; n];
        for &s in &t.a {
            role[s] = Role::Start;
        }
        for &s in &t.b {
            role[s] = Role::End;
        }
        // ln of the reactive flux out of every state.
        let mut leaving: Vec<Vec<f64>> = vec![Vec::new(); n];
        for (e, f) in net.edges.iter().zip(&t.ln_flux) {
            leaving[e.a].push(f[0]);
            leaving[e.b].push(f[1]);
        }
        let ln_out: Vec<f64> = leaving.iter().map(|l| log_sum_exp(l)).collect();
        let mut arcs = Vec::new();
        for &s in &t.a {
            arcs.push((source, s, 0.0, usize::MAX));
        }
        for (k, (e, f)) in net.edges.iter().zip(&t.ln_flux).enumerate() {
            for (from, to, ln_f) in [(e.a, e.b, f[0]), (e.b, e.a, f[1])] {
                if role[to] == Role::Start || role[from] == Role::End || ln_f == f64::NEG_INFINITY {
                    continue;
                }
                let w = if role[from] == Role::Start {
                    t.ln_total - ln_f
                } else {
                    ln_out[from] - ln_f
                };
                if w.is_finite() {
                    arcs.push((from, to, w.max(0.0), k));
                }
            }
        }
        for &s in &t.b {
            arcs.push((s, sink, 0.0, usize::MAX));
        }
        let mut out = vec![Vec::new(); n + 2];
        for (m, arc) in arcs.iter().enumerate() {
            out[arc.0].push(m);
        }
        Self {
            arcs,
            out,
            source,
            sink,
        }
    }

    /// The shortest way from `from` to the sink without the nodes and arcs blocked: its arcs.
    fn shortest(&self, from: usize, nodes: &[bool], arcs: &HashSet<usize>) -> Option<Vec<usize>> {
        let count = self.out.len();
        let mut dist = vec![f64::INFINITY; count];
        let mut came = vec![usize::MAX; count];
        let mut done = vec![false; count];
        let mut heap = BinaryHeap::new();
        dist[from] = 0.0;
        heap.push(Near(0.0, from));
        while let Some(Near(d, i)) = heap.pop() {
            if done[i] || d > dist[i] {
                continue;
            }
            done[i] = true;
            if i == self.sink {
                break;
            }
            for &m in &self.out[i] {
                let (_, j, w, _) = self.arcs[m];
                if done[j] || nodes[j] || arcs.contains(&m) {
                    continue;
                }
                let v = d + w;
                if v < dist[j] {
                    dist[j] = v;
                    came[j] = m;
                    heap.push(Near(v, j));
                }
            }
        }
        if !done[self.sink] {
            return None;
        }
        let mut chain = Vec::new();
        let mut here = self.sink;
        while here != from {
            let m = came[here];
            chain.push(m);
            here = self.arcs[m].0;
        }
        chain.reverse();
        Some(chain)
    }

    fn cost(&self, chain: &[usize]) -> f64 {
        let mut c = 0.0;
        for &m in chain {
            c += self.arcs[m].2;
        }
        c
    }
}

/// The `most` most probable reactive paths without loops (Yen's algorithm on `-ln p`), the most
/// probable first; a path's value is its probability.
pub fn ranked_paths(net: &FluxNetwork, t: &Tpt, most: usize) -> Vec<Path> {
    let chain = Chain::of(net, t);
    let count = chain.out.len();
    let none = vec![false; count];
    let Some(first) = chain.shortest(chain.source, &none, &HashSet::new()) else {
        return Vec::new();
    };
    let mut kept: Vec<Vec<usize>> = vec![first];
    let mut seen: HashSet<Vec<usize>> = kept.iter().cloned().collect();
    let mut spare: Vec<(f64, Vec<usize>)> = Vec::new();
    while kept.len() < most {
        let last = kept[kept.len() - 1].clone();
        let mut nodes = vec![chain.source];
        nodes.extend(last.iter().map(|&m| chain.arcs[m].1));
        for i in 0..last.len() {
            let root = &last[..i];
            let mut blocked_arcs = HashSet::new();
            for p in &kept {
                if p.len() > i && p[..i] == *root {
                    blocked_arcs.insert(p[i]);
                }
            }
            let mut blocked = vec![false; count];
            for &v in &nodes[..i] {
                blocked[v] = true;
            }
            let Some(spur) = chain.shortest(nodes[i], &blocked, &blocked_arcs) else {
                continue;
            };
            let mut whole = root.to_vec();
            whole.extend(spur);
            if seen.insert(whole.clone()) {
                spare.push((chain.cost(&whole), whole));
            }
        }
        if spare.is_empty() {
            break;
        }
        let best = (0..spare.len())
            .min_by(|&p, &q| {
                let (x, y) = (&spare[p], &spare[q]);
                x.0.total_cmp(&y.0)
                    .then(x.1.len().cmp(&y.1.len()))
                    .then(x.1.cmp(&y.1))
            })
            .unwrap_or(0);
        kept.push(spare.remove(best).1);
    }
    kept.iter()
        .map(|p| {
            let real: Vec<usize> = p
                .iter()
                .copied()
                .filter(|&m| chain.arcs[m].3 != usize::MAX)
                .collect();
            let mut states = Vec::new();
            if let Some(&m) = real.first() {
                states.push(chain.arcs[m].0);
            }
            states.extend(real.iter().map(|&m| chain.arcs[m].1));
            Path {
                states,
                edges: real.iter().map(|&m| chain.arcs[m].3).collect(),
                value: (-chain.cost(p)).exp(),
            }
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::Barrier;
    use super::*;

    /// A chain of `n` states of equal energy and equal barriers.
    fn flat_chain(n: usize) -> FluxNetwork {
        let energies = vec![0.0; n];
        let barriers: Vec<Barrier> = (0..n - 1)
            .map(|k| Barrier {
                a: k,
                b: k + 1,
                top: 10.0,
                link: k,
            })
            .collect();
        FluxNetwork::eyring(&energies, &barriers, 0.6, 29.0).unwrap()
    }

    #[test]
    fn the_committors_of_a_chain_have_their_closed_form() {
        // Equal rates both ways: q+_i = i / (n - 1).
        let n = 7;
        let net = flat_chain(n);
        let t = tpt(&net, &[0], &[n - 1]).unwrap();
        for i in 0..n {
            let want = i as f64 / (n - 1) as f64;
            assert!((t.forward[i] - want).abs() < 1e-14, "{i}");
            assert!((t.backward[i] - (1.0 - want)).abs() < 1e-14, "{i}");
        }
        // A chain with a slope: rates k+ = r k- everywhere; q+_i = (1 - s^i) / (1 - s^(n-1)),
        // s = 1 / r (the gambler's ruin).
        let step = 0.9;
        let energies: Vec<f64> = (0..n).map(|i| -step * i as f64).collect();
        let barriers: Vec<Barrier> = (0..n - 1)
            .map(|k| Barrier {
                a: k,
                b: k + 1,
                top: 8.0 - step * k as f64,
                link: k,
            })
            .collect();
        let kt = 0.6;
        let net = FluxNetwork::eyring(&energies, &barriers, kt, 29.0).unwrap();
        let t = tpt(&net, &[0], &[n - 1]).unwrap();
        // k+_i / k-_{i+1} = exp(step / kt): s = exp(-step / kt).
        let s = (-step / kt).exp();
        for i in 0..n {
            let want = (1.0 - s.powi(i as i32)) / (1.0 - s.powi((n - 1) as i32));
            assert!((t.forward[i] - want).abs() < 1e-13, "{i}: {}", t.forward[i]);
        }
        // Detailed balance: q- = 1 - q+.
        for i in 0..n {
            assert!((t.forward[i] + t.backward[i] - 1.0).abs() < 1e-13);
        }
    }

    #[test]
    fn the_net_flux_is_conserved_and_the_pathways_add_up() {
        // A diamond 0 -> {1, 2} -> 3 with an extra link 1 - 2 and a dead end 4 on 1.
        let energies = [0.0, 1.0, 2.0, -3.0, 0.5];
        let barriers = [
            Barrier {
                a: 0,
                b: 1,
                top: 10.0,
                link: 0,
            },
            Barrier {
                a: 0,
                b: 2,
                top: 11.0,
                link: 1,
            },
            Barrier {
                a: 1,
                b: 3,
                top: 12.0,
                link: 2,
            },
            Barrier {
                a: 2,
                b: 3,
                top: 11.5,
                link: 3,
            },
            Barrier {
                a: 1,
                b: 2,
                top: 9.0,
                link: 4,
            },
            Barrier {
                a: 1,
                b: 4,
                top: 4.0,
                link: 5,
            },
        ];
        let net = FluxNetwork::eyring(&energies, &barriers, 0.6, 29.0).unwrap();
        let t = tpt(&net, &[0], &[3]).unwrap();
        // At every state between A and B the net flux in equals the net flux out.
        for i in [1, 2, 4] {
            let mut balance = 0.0;
            for (k, e) in net.edges.iter().enumerate() {
                let c = t.net_share(k);
                if e.a == i {
                    balance += c;
                }
                if e.b == i {
                    balance -= c;
                }
            }
            assert!(balance.abs() < 1e-12, "{i}: {balance}");
        }
        // What leaves A reaches B.
        assert!((t.into_b[0] / t.total() - 1.0).abs() < 1e-12);
        // The pathways carry all of the flux.
        let p = pathways(&net, &t, 20);
        let carried: f64 = p.iter().map(|q| q.value).sum();
        assert!((carried / t.total() - 1.0).abs() < 1e-9, "{carried}");
        assert!(p.windows(2).all(|w| w[0].value >= w[1].value));
        for q in &p {
            assert_eq!(q.states.first(), Some(&0));
            assert_eq!(q.states.last(), Some(&3));
        }
        // The ranked paths: probabilities that fall, the most probable the widest here, and
        // with all loop-free paths together less than one.
        let r = ranked_paths(&net, &t, 10);
        assert!(r.windows(2).all(|w| w[0].value >= w[1].value - 1e-15));
        let sum: f64 = r.iter().map(|q| q.value).sum();
        assert!(sum <= 1.0 + 1e-12 && sum > 0.0, "{sum}");
        assert_eq!(r[0].states.first(), Some(&0));
        assert_eq!(r[0].states.last(), Some(&3));
        assert_eq!(r[0].edges.len() + 1, r[0].states.len());
        // Rate: the flux over the population that came from A last.
        assert!((t.rate - t.total() / t.last_in_a).abs() <= 1e-12 * t.rate);
    }

    #[test]
    fn several_ends_share_the_flux_by_their_committors() {
        // 0 in the middle, 1 behind a low barrier, 2 behind a high one.
        let energies = [0.0, -1.0, -1.0];
        let barriers = [
            Barrier {
                a: 0,
                b: 1,
                top: 5.0,
                link: 0,
            },
            Barrier {
                a: 0,
                b: 2,
                top: 6.0,
                link: 1,
            },
        ];
        let kt = 0.5;
        let net = FluxNetwork::eyring(&energies, &barriers, kt, 29.0).unwrap();
        let t = tpt(&net, &[0], &[1, 2]).unwrap();
        let share = t.into_b[0] / (t.into_b[0] + t.into_b[1]);
        // The ratio of the rate constants out of 0.
        let want = 1.0 / (1.0 + (-1.0 / kt).exp());
        assert!((share - want).abs() < 1e-13);
        assert!(tpt(&net, &[0], &[0]).is_err());
        assert!(tpt(&net, &[], &[1]).is_err());
    }
}
