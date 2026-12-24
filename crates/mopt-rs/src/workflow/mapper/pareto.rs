//! `priority=pareto`: the next minimum is one that no other beats in every respect. A
//! candidate is beaten (dominated) when another is at least as good in all objectives and
//! better in one; the candidates that nothing beats are the Pareto front, and one of them is
//! drawn at random (the generator of the run, `rng_seed`), all alike.
//!
//! The objectives (`priority_objectives`, `','` between them): `energy` (lower is better),
//! `visits` (jobs started from the minimum; fewer is better), `untried` (tasks left; more is
//! better), `links` (transition states that join it; fewer is better). With an energy scale
//! there is a weight to choose between energy and novelty (the temperature of `boltzmann`, the
//! penalty of `tabu`); the front needs none.
//!
//! The same rule as a Python class is the example of `priority=python:MODULE:CLASS`
//! (`mopt_rs.mapper_plugins.Pareto`, `docs/source/mapper.md`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;

use super::network::Network;
use super::priority::{Candidate, ExplorationPriority};
use crate::core_infra::rng::Rng;
use crate::error::{MoptError, MoptResult};

/// What a candidate is judged by; smaller is better for all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Objective {
    /// Its energy.
    Energy,
    /// The jobs started from it.
    Visits,
    /// The tasks it has left (negated: more is better).
    Untried,
    /// The transition states that join it.
    Links,
}

impl Objective {
    const ALL: [(&'static str, Self); 4] = [
        ("energy", Self::Energy),
        ("visits", Self::Visits),
        ("untried", Self::Untried),
        ("links", Self::Links),
    ];

    fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, o)| *o == self)
            .map_or("", |(n, _)| n)
    }

    fn of(self, network: &Network, c: &Candidate) -> f64 {
        match self {
            Self::Energy => c.energy,
            Self::Visits => c.visits as f64,
            Self::Untried => -(c.untried as f64),
            Self::Links => network.edges_of(c.node).count() as f64,
        }
    }
}

/// The rule `pareto`.
#[derive(Debug, Clone)]
pub struct ParetoPriority {
    objectives: Vec<Objective>,
    scores: Vec<f64>,
    reason: Option<String>,
}

impl ParetoPriority {
    /// Its name.
    pub const NAME: &'static str = "pareto";

    /// The rule with its settings (`objectives`; energy, visits and untried by default).
    pub fn new(options: &BTreeMap<String, String>) -> MoptResult<Self> {
        let mut objectives = vec![Objective::Energy, Objective::Visits, Objective::Untried];
        for (key, value) in options {
            if key != "objectives" {
                return Err(MoptError::parse(format!(
                    "priority=pareto has no setting priority_{key} (objectives)"
                )));
            }
            objectives.clear();
            for name in value.split(',').map(str::trim) {
                let found = Objective::ALL
                    .iter()
                    .find(|(n, _)| n.eq_ignore_ascii_case(name))
                    .map(|(_, o)| *o)
                    .ok_or_else(|| {
                        MoptError::parse(format!(
                            "priority_objectives: '{name}' (energy, visits, untried, links)"
                        ))
                    })?;
                if !objectives.contains(&found) {
                    objectives.push(found);
                }
            }
        }
        Ok(Self {
            objectives,
            scores: Vec::new(),
            reason: None,
        })
    }
}

/// The rows that no other row beats: at least as small in every column and smaller in one.
pub fn pareto_front(rows: &[Vec<f64>]) -> Vec<usize> {
    let beats = |a: &[f64], b: &[f64]| {
        a.iter().zip(b).all(|(x, y)| x <= y) && a.iter().zip(b).any(|(x, y)| x < y)
    };
    (0..rows.len())
        .filter(|&i| !rows.iter().any(|r| beats(r, &rows[i])))
        .collect()
}

impl ExplorationPriority for ParetoPriority {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn select(
        &mut self,
        network: &Network,
        candidates: &[Candidate],
        _job: usize,
        rng: &mut Rng,
    ) -> MoptResult<Option<usize>> {
        let rows: Vec<Vec<f64>> = candidates
            .iter()
            .map(|c| self.objectives.iter().map(|o| o.of(network, c)).collect())
            .collect();
        let front = pareto_front(&rows);
        self.scores = vec![0.0; candidates.len()];
        for &k in &front {
            self.scores[k] = 1.0 / front.len() as f64;
        }
        if front.is_empty() {
            return Ok(None);
        }
        let pick = front[((rng.next_f64() * front.len() as f64) as usize).min(front.len() - 1)];
        let names: Vec<&str> = self.objectives.iter().map(|o| o.name()).collect();
        self.reason = Some(format!(
            "one of the {} of {} minima that no other beats in {}",
            front.len(),
            candidates.len(),
            names.join(", ")
        ));
        Ok(Some(pick))
    }

    fn last_scores(&self) -> &[f64] {
        &self.scores
    }

    fn reason(&self) -> Option<String> {
        self.reason.clone()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_front_is_what_nothing_beats() {
        let rows = |r: &[[f64; 2]]| r.iter().map(|x| x.to_vec()).collect::<Vec<_>>();
        assert_eq!(
            pareto_front(&rows(&[[0.0, 3.0], [1.0, 1.0], [2.0, 1.0], [3.0, 0.0]])),
            [0, 1, 3]
        );
        // Equal rows do not beat each other; one best row stands alone.
        assert_eq!(pareto_front(&rows(&[[1.0, 1.0], [1.0, 1.0]])), [0, 1]);
        assert_eq!(pareto_front(&rows(&[[1.0, 1.0], [0.0, 0.0]])), [1]);
        assert!(pareto_front(&[]).is_empty());
    }

    #[test]
    fn only_the_front_is_chosen_and_all_of_it() {
        let net = Network::new(Vec::new());
        let c = |node, energy, visits, untried| Candidate {
            node,
            energy,
            visits,
            untried,
        };
        let pool = [
            c(0, -1.0, 9, 1),
            c(1, -0.9, 0, 5),
            c(2, -0.8, 1, 5),
            c(3, -0.7, 0, 6),
        ];
        let mut rule = ParetoPriority::new(&BTreeMap::new()).unwrap();
        let mut rng = Rng::from_seed(3);
        let mut seen = [0; 4];
        for job in 0..300 {
            seen[rule.select(&net, &pool, job, &mut rng).unwrap().unwrap()] += 1;
        }
        assert_eq!(seen[2], 0);
        assert!(seen[0] > 60 && seen[1] > 60 && seen[3] > 60, "{seen:?}");
        assert!(rule.reason().unwrap().contains("3 of 4 minima"));
        let with =
            |v: &str| ParetoPriority::new(&[("objectives".to_string(), v.to_string())].into());
        assert!(with("energy,colour").is_err());
        let mut energy = with("energy").unwrap();
        assert_eq!(energy.select(&net, &pool, 0, &mut rng).unwrap(), Some(0));
    }
}
