//! Kinetic analyses of a network of minima joined by bottlenecks (transition states, crossing
//! points), for the report of `run_mapper`: transition path theory between two sets of minima
//! ([`tpt`]), the slow relaxations and the metastable sets of PCCA+ ([`pcca`]), the clusters of
//! minima joined by low barriers ([`clusters`]), and the energetic span of a profile
//! ([`span`]).
//!
//! The network is kept in flux form ([`FluxNetwork`]): every state has a weight `pi_i`
//! (`ln pi_i = -(E_i - E_min) / kT`) and every bottleneck a symmetric flux
//! `F = pi_a k_ab = pi_b k_ba`, so that detailed balance holds by construction. The rate
//! constants are those of Eyring (H. Eyring, J. Chem. Phys. 1935, 3, 107, DOI
//! 10.1063/1.1749604), `k_ab = (k_B T / h) exp(-(E_ts - E_a) / kT)`, with a bottleneck taken no
//! lower than either of its minima, as the clamp `consistent` of [`crate::kinetics`] does;
//! parallel bottlenecks between two states add up.
//!
//! Every linear system of the analyses is a weighted graph Laplacian of the fluxes with some
//! states held fixed ([`GroundedLaplacian`]). It is factored by elimination that computes
//! every pivot as the sum of the weights that are left (W. K. Grassmann, M. I. Taksar,
//! D. P. Heyman, Oper. Res. 1985, 33, 1107, DOI 10.1287/opre.33.5.1107; as a graph
//! transformation of a network, S. A. Trygubenko, D. J. Wales, J. Chem. Phys. 2006, 124,
//! 234110, DOI 10.1063/1.2198806): nothing is subtracted, so that rate constants over hundreds
//! of orders of magnitude keep their relative accuracy. The states are eliminated in the order
//! of their fewest neighbours (ties by number), so that the sparse networks of an exploration
//! fill in little. Fluxes more than `exp(-700)` below the largest are left out, as
//! [`crate::kinetics::generator`] does.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

pub mod clusters;
pub mod pcca;
pub mod span;
pub mod tpt;

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{MoptError, MoptResult};
use crate::math::stable::log_sum_exp;

/// Fluxes more than this far below the largest (in `ln`) are left out.
pub const LN_FLOOR: f64 = -700.0;

/// A bottleneck between two states for [`FluxNetwork::eyring`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Barrier {
    /// One state.
    pub a: usize,
    /// The other state.
    pub b: usize,
    /// The energy of the bottleneck (the unit of the energies of the states).
    pub top: f64,
    /// The number of the bottleneck for the caller (kept on its edge).
    pub link: usize,
}

/// An edge of a network in flux form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluxEdge {
    /// One state.
    pub a: usize,
    /// The other state.
    pub b: usize,
    /// `ln F` with `F = pi_a k_ab = pi_b k_ba` (1/s, with the weights of
    /// [`FluxNetwork::ln_pi`]).
    pub ln_flux: f64,
    /// The number of the bottleneck for the caller.
    pub link: usize,
}

/// A network with detailed balance in flux form.
#[derive(Debug, Clone, PartialEq)]
pub struct FluxNetwork {
    /// `ln pi` of every state (any offset; that of [`FluxNetwork::eyring`] puts the largest at
    /// 0).
    pub ln_pi: Vec<f64>,
    /// The edges, one per bottleneck (parallel ones kept apart).
    pub edges: Vec<FluxEdge>,
}

impl FluxNetwork {
    /// The network of the states of `energies` and the bottlenecks `barriers` with the rate
    /// constants of Eyring at `kt` (the unit of the energies) and `ln (k_B T / h)` =
    /// `ln_prefactor` (1/s). A bottleneck is taken no lower than either of its states; one of a
    /// state to itself, or with an energy that is not finite, is left out.
    pub fn eyring(
        energies: &[f64],
        barriers: &[Barrier],
        kt: f64,
        ln_prefactor: f64,
    ) -> MoptResult<Self> {
        if !(kt > 0.0 && kt.is_finite()) {
            return Err(MoptError::config("flux network: kT must be positive"));
        }
        if energies.iter().any(|e| !e.is_finite()) {
            return Err(MoptError::config(
                "flux network: every state needs a finite energy",
            ));
        }
        let low = energies.iter().copied().fold(f64::INFINITY, f64::min);
        let ln_pi = energies.iter().map(|e| -(e - low) / kt).collect();
        let n = energies.len();
        let edges = barriers
            .iter()
            .filter(|b| b.a < n && b.b < n && b.a != b.b && b.top.is_finite())
            .map(|b| {
                let top = b.top.max(energies[b.a]).max(energies[b.b]);
                FluxEdge {
                    a: b.a,
                    b: b.b,
                    ln_flux: ln_prefactor - (top - low) / kt,
                    link: b.link,
                }
            })
            .collect();
        Ok(Self { ln_pi, edges })
    }

    /// The number of states.
    pub fn len(&self) -> usize {
        self.ln_pi.len()
    }

    /// Whether it has no state.
    pub fn is_empty(&self) -> bool {
        self.ln_pi.is_empty()
    }

    /// `ln` of the sum of the weights.
    pub fn ln_total(&self) -> f64 {
        log_sum_exp(&self.ln_pi)
    }

    /// `ln k` of the edge `e` from its state `a` to `b` (`forward`) or back.
    pub fn ln_rate(&self, e: &FluxEdge, forward: bool) -> f64 {
        e.ln_flux - self.ln_pi[if forward { e.a } else { e.b }]
    }

    /// The largest `ln F` (`-inf` without edges).
    pub fn ln_top(&self) -> f64 {
        self.edges
            .iter()
            .map(|e| e.ln_flux)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// The weights of the edges relative to the largest, `(a, b, F / F_max)`, those below
    /// [`LN_FLOOR`] left out; and `ln F_max`.
    pub fn weights(&self) -> (Vec<(usize, usize, f64)>, f64) {
        let top = self.ln_top();
        let w = self
            .edges
            .iter()
            .filter(|e| e.ln_flux - top >= LN_FLOOR)
            .map(|e| (e.a, e.b, (e.ln_flux - top).exp()))
            .collect();
        (w, top)
    }

    /// The connected part of every state over the edges that are kept (numbered in the order of
    /// their first state, so that the part of state 0 is 0).
    pub fn components(&self) -> Vec<usize> {
        let n = self.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn root(parent: &mut [usize], mut a: usize) -> usize {
            while parent[a] != a {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }
            a
        }
        for (a, b, _) in self.weights().0 {
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
        let mut number: BTreeMap<usize, usize> = BTreeMap::new();
        (0..n)
            .map(|i| {
                let r = root(&mut parent, i);
                let next = number.len();
                *number.entry(r).or_insert(next)
            })
            .collect()
    }

    /// The network of groups of states (`group[i]`: the group of state `i`, below `groups`;
    /// `usize::MAX`: left out), each group at equilibrium inside (local equilibrium: the
    /// conformers of a chemical species that change into each other quickly): `pi` of a group
    /// the sum of those of its states, and one edge for every two groups that edges join, its
    /// flux the sum of theirs (`pi_I k_IJ = sum_(i in I, j in J) pi_i k_ij`), so that the
    /// rates between the groups are the averages of the rates out of their states over their
    /// equilibrium. The edges in the order of their groups (`a < b`); the `link` of an edge is
    /// that of the edge of the largest flux between the two groups (the lowest bottleneck; ties
    /// by the order of the edges). Also, for every edge, the edges of `self` it sums (the
    /// largest flux first, ties by their order). Edges within a group are left out.
    pub fn lumped(&self, group: &[usize], groups: usize) -> (Self, Vec<Vec<usize>>) {
        let mut members: Vec<Vec<f64>> = vec![Vec::new(); groups];
        for (i, &g) in group.iter().enumerate().take(self.len()) {
            if g < groups {
                members[g].push(self.ln_pi[i]);
            }
        }
        let ln_pi: Vec<f64> = members
            .iter()
            .map(|m| {
                if m.is_empty() {
                    f64::NEG_INFINITY
                } else {
                    log_sum_exp(m)
                }
            })
            .collect();
        let mut pairs: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (k, e) in self.edges.iter().enumerate() {
            let (ga, gb) = (
                group.get(e.a).copied().unwrap_or(usize::MAX),
                group.get(e.b).copied().unwrap_or(usize::MAX),
            );
            if ga >= groups || gb >= groups || ga == gb {
                continue;
            }
            pairs.entry((ga.min(gb), ga.max(gb))).or_default().push(k);
        }
        let mut edges = Vec::with_capacity(pairs.len());
        let mut from = Vec::with_capacity(pairs.len());
        for ((a, b), mut list) in pairs {
            list.sort_by(|&x, &y| {
                self.edges[y]
                    .ln_flux
                    .total_cmp(&self.edges[x].ln_flux)
                    .then(x.cmp(&y))
            });
            let fluxes: Vec<f64> = list.iter().map(|&k| self.edges[k].ln_flux).collect();
            edges.push(FluxEdge {
                a,
                b,
                ln_flux: log_sum_exp(&fluxes),
                link: self.edges[list[0]].link,
            });
            from.push(list);
        }
        (Self { ln_pi, edges }, from)
    }

    /// The network of the states `keep` (in that order) and the edges between them; and for
    /// every edge kept its index in this network.
    pub fn restricted(&self, keep: &[usize]) -> (Self, Vec<usize>) {
        let mut index = vec![usize::MAX; self.len()];
        for (k, &s) in keep.iter().enumerate() {
            if s < index.len() {
                index[s] = k;
            }
        }
        let mut edges = Vec::new();
        let mut from = Vec::new();
        for (k, e) in self.edges.iter().enumerate() {
            if index[e.a] != usize::MAX && index[e.b] != usize::MAX {
                edges.push(FluxEdge {
                    a: index[e.a],
                    b: index[e.b],
                    ..*e
                });
                from.push(k);
            }
        }
        (
            Self {
                ln_pi: keep.iter().map(|&s| self.ln_pi[s]).collect(),
                edges,
            },
            from,
        )
    }
}

/// The weighted Laplacian `L` of a graph (`L_ii` the sum of the weights of `i`, `L_ij = -w_ij`)
/// on its free states, the others held at 0 (grounded), factored by subtraction-free
/// elimination.
#[derive(Debug, Clone)]
pub struct GroundedLaplacian {
    n: usize,
    /// The free states in the order of their elimination.
    order: Vec<usize>,
    /// The pivot of every step (the weights of the state then left, to the grounded states
    /// too).
    pivots: Vec<f64>,
    /// The weights of every step to the free states eliminated after it.
    rows: Vec<Vec<(usize, f64)>>,
}

impl GroundedLaplacian {
    /// The factor of the Laplacian of `n` states with the edge weights `weights` (`(a, b, w)`,
    /// `w > 0`; parallel edges add) and the states `grounded` held.
    pub fn new(n: usize, weights: &[(usize, usize, f64)], grounded: &[bool]) -> Self {
        let free = |i: usize| !grounded.get(i).copied().unwrap_or(false);
        let mut adjacent: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n];
        let mut ground = vec![0.0; n];
        for &(a, b, w) in weights {
            if a >= n || b >= n || a == b || w.is_nan() || w <= 0.0 {
                continue;
            }
            match (free(a), free(b)) {
                (true, true) => {
                    *adjacent[a].entry(b).or_insert(0.0) += w;
                    *adjacent[b].entry(a).or_insert(0.0) += w;
                }
                (true, false) => ground[a] += w,
                (false, true) => ground[b] += w,
                (false, false) => {}
            }
        }
        let mut queue: BTreeSet<(usize, usize)> = (0..n)
            .filter(|&i| free(i))
            .map(|i| (adjacent[i].len(), i))
            .collect();
        let mut degree: Vec<usize> = adjacent.iter().map(BTreeMap::len).collect();
        let mut order = Vec::with_capacity(queue.len());
        let mut pivots = Vec::with_capacity(queue.len());
        let mut rows = Vec::with_capacity(queue.len());
        while let Some((_, k)) = queue.pop_first() {
            let row: Vec<(usize, f64)> = std::mem::take(&mut adjacent[k]).into_iter().collect();
            let pivot = ground[k] + row.iter().map(|(_, w)| w).sum::<f64>();
            for &(i, _) in &row {
                queue.remove(&(degree[i], i));
                adjacent[i].remove(&k);
            }
            if pivot > 0.0 {
                for (p, &(i, wi)) in row.iter().enumerate() {
                    ground[i] += wi * ground[k] / pivot;
                    for &(j, wj) in &row[p + 1..] {
                        let w = wi * wj / pivot;
                        *adjacent[i].entry(j).or_insert(0.0) += w;
                        *adjacent[j].entry(i).or_insert(0.0) += w;
                    }
                }
            }
            for &(i, _) in &row {
                degree[i] = adjacent[i].len();
                queue.insert((degree[i], i));
            }
            order.push(k);
            pivots.push(pivot);
            rows.push(row);
        }
        Self {
            n,
            order,
            pivots,
            rows,
        }
    }

    /// The solution `x` of `L x = b` on the free states (the entries of `b` of the grounded
    /// states are not read; `x` is 0 there). A free state that no edge joins to a grounded
    /// state gets NaN.
    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        let mut y: Vec<f64> = (0..self.n)
            .map(|i| b.get(i).copied().unwrap_or(0.0))
            .collect();
        for (step, &k) in self.order.iter().enumerate() {
            let d = self.pivots[step];
            if d > 0.0 {
                let yk = y[k] / d;
                for &(j, w) in &self.rows[step] {
                    y[j] += w * yk;
                }
            }
        }
        let mut x = vec![0.0; self.n];
        for (step, &k) in self.order.iter().enumerate().rev() {
            let d = self.pivots[step];
            if d.is_nan() || d <= 0.0 {
                x[k] = f64::NAN;
                continue;
            }
            let mut s = y[k];
            for &(j, w) in &self.rows[step] {
                s += w * x[j];
            }
            x[k] = s / d;
        }
        x
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::kinetics::conditions::{Clamp, Conditions};
    use crate::kinetics::network::{Bottleneck, KineticNetwork, KineticState};
    use crate::kinetics::rate::eyring::Eyring;
    use crate::kinetics::RateSet;

    #[test]
    fn groups_sum_their_weights_and_the_fluxes_between_them() {
        // States 0, 1 (group 0), 2 (group 1), 3 (group 2), 4 left out; edges 0-1 (inside),
        // 0-2 and 1-2 (parallel between groups 0 and 1, the second the larger), 2-3, 3-4.
        let net = FluxNetwork {
            ln_pi: vec![0.0, -1.0, -2.0, -0.5, -3.0],
            edges: vec![
                FluxEdge {
                    a: 0,
                    b: 1,
                    ln_flux: 1.0,
                    link: 10,
                },
                FluxEdge {
                    a: 0,
                    b: 2,
                    ln_flux: -4.0,
                    link: 11,
                },
                FluxEdge {
                    a: 2,
                    b: 1,
                    ln_flux: -3.0,
                    link: 12,
                },
                FluxEdge {
                    a: 3,
                    b: 2,
                    ln_flux: -5.0,
                    link: 13,
                },
                FluxEdge {
                    a: 3,
                    b: 4,
                    ln_flux: -1.0,
                    link: 14,
                },
            ],
        };
        let (g, from) = net.lumped(&[0, 0, 1, 2, usize::MAX], 3);
        assert!((g.ln_pi[0] - (1.0f64 + (-1.0f64).exp()).ln()).abs() < 1e-15);
        assert_eq!((g.ln_pi[1], g.ln_pi[2]), (-2.0, -0.5));
        assert_eq!(g.edges.len(), 2);
        let e = g.edges[0];
        assert_eq!((e.a, e.b, e.link), (0, 1, 12));
        assert!((e.ln_flux - ((-4.0f64).exp() + (-3.0f64).exp()).ln()).abs() < 1e-15);
        assert_eq!(from[0], vec![2, 1]);
        assert_eq!((g.edges[1].a, g.edges[1].b, g.edges[1].link), (1, 2, 13));
        // The rate out of a group is the average of those of its states at equilibrium.
        let k01 = (e.ln_flux - g.ln_pi[0]).exp();
        let by_states = ((-4.0f64).exp() + (-3.0f64).exp()) / (1.0 + (-1.0f64).exp());
        assert!((k01 - by_states).abs() < 1e-15 * by_states.max(1.0));
    }

    #[test]
    fn the_rates_are_those_of_eyring_with_the_consistent_clamp() {
        // Three states and four bottlenecks (one below its upper state, two in parallel).
        let h = crate::domain::Units::KCAL_MOL_TO_HARTREE;
        let energies = [0.0, 3.0, -1.0];
        let tops = [(0, 1, 12.0), (1, 2, 2.0), (0, 2, 15.0), (0, 2, 16.0)];
        let mut net = KineticNetwork::default();
        for (i, &e) in energies.iter().enumerate() {
            net.states
                .push(KineticState::with_energy(i, &format!("EQ{i}"), e * h));
        }
        for (k, &(a, b, t)) in tops.iter().enumerate() {
            net.bottlenecks
                .push(Bottleneck::saddle(k, &format!("TS{k}"), [a, b], t * h));
        }
        let c = Conditions {
            clamp: Clamp::Consistent,
            ..Conditions::default()
        };
        let rates = RateSet::assemble(&net, &Eyring, &[], &c).unwrap();
        let g = rates.generator().unwrap();
        let kt = c.kt() / h;
        let barriers: Vec<Barrier> = tops
            .iter()
            .enumerate()
            .map(|(k, &(a, b, top))| Barrier { a, b, top, link: k })
            .collect();
        let flux = FluxNetwork::eyring(&energies, &barriers, kt, c.ln_kt_over_h()).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    continue;
                }
                let ours: Vec<f64> = flux
                    .edges
                    .iter()
                    .filter_map(|e| match (e.a, e.b) {
                        (a, b) if a == j && b == i => Some(flux.ln_rate(e, true)),
                        (a, b) if a == i && b == j => Some(flux.ln_rate(e, false)),
                        _ => None,
                    })
                    .collect();
                let mine = if ours.is_empty() {
                    f64::NEG_INFINITY
                } else {
                    log_sum_exp(&ours)
                };
                let theirs = g.ln_rate(i, j);
                assert!(
                    (mine - theirs).abs() < 1e-10 || mine == theirs,
                    "{j} -> {i}: {mine} {theirs}"
                );
            }
        }
    }

    #[test]
    fn the_grounded_laplacian_is_solved_without_loss_over_many_orders() {
        // A chain 0 - 1 - 2 - 3 with weights 1, 1e-200, 1; 0 and 3 grounded: x of b = e_1.
        let w = [(0, 1, 1.0), (1, 2, 1e-200), (2, 3, 1.0)];
        let g = GroundedLaplacian::new(4, &w, &[true, false, false, true]);
        let x = g.solve(&[0.0, 1.0, 0.0, 0.0]);
        // L = [[1 + 1e-200, -1e-200], [-1e-200, 1 + 1e-200]] on 1, 2.
        assert!((x[1] - 1.0).abs() < 1e-15);
        assert!((x[2] / 1e-200 - 1.0).abs() < 1e-12, "{}", x[2]);
        // A dense check: a random graph against the dense solve.
        let mut rng = crate::core_infra::rng::Rng::from_seed(7);
        let n = 9;
        let mut w = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                if rng.next_f64() < 0.5 {
                    w.push((a, b, rng.uniform(0.1, 2.0)));
                }
            }
        }
        w.push((0, 1, 0.5));
        let grounded: Vec<bool> = (0..n).map(|i| i == 0).collect();
        let g = GroundedLaplacian::new(n, &w, &grounded);
        let b: Vec<f64> = (0..n).map(|i| i as f64 - 3.0).collect();
        let x = g.solve(&b);
        let mut l = faer::Mat::<f64>::zeros(n, n);
        for &(a, c, v) in &w {
            l[(a, a)] += v;
            l[(c, c)] += v;
            l[(a, c)] -= v;
            l[(c, a)] -= v;
        }
        for i in 1..n {
            if x[i].is_nan() {
                continue;
            }
            let r: f64 = (1..n).map(|j| l[(i, j)] * x[j]).sum::<f64>() - b[i];
            assert!(r.abs() < 1e-10, "{i}: {r}");
        }
    }
}
