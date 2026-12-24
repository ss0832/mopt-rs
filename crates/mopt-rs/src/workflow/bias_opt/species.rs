//! The table of the constants of bias potentials that stand for chemical species, and the
//! assignment of a set of constants to the species nearest to it.
//!
//! A species (a ligand, a substituent, a solvent shell) is represented by the values of the
//! parameters of a bias potential that were fitted to data of that species and then kept: one
//! row of the table per species, one column per parameter. Given parameters from an
//! optimization (the values that make a barrier low or a selectivity high), the species are
//! ranked by their distance from them:
//!
//! | Distance | Formula |
//! |---|---|
//! | `euclidean` | `sqrt(sum_k w_k (d_k / s_k)^2)` |
//! | `manhattan` | `sum_k w_k abs(d_k / s_k)` |
//! | `frobenius` | the parameters arranged in a matrix of `rows` rows (one row per site of the species, the columns the kinds of constants): `sqrt(sum_ij w_ij (D_ij / s_ij)^2)`, reported with the norm of every row; with `permute_rows`, the smallest over the orders of the rows (sites that are equivalent) |
//!
//! `d = p - p_species`, `w` are weights (1 by default), and `s` are the scales of the columns:
//! 1 (`none`), the range of the column over the species (`range`), or its standard deviation
//! (`std`). Parameters of different units (a well depth and an angle) need a scale to be
//! compared; `range` is the default. A column on which all species agree has no scale and
//! counts with scale 1.
//!
//! The table is a CSV file: a header `species,<parameter>,...` and one line per species.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;
use std::path::Path;

use crate::error::{MoptError, MoptResult};

/// The parameters of the species.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeciesTable {
    /// The names of the parameters (the columns).
    pub parameters: Vec<String>,
    /// The species with their values.
    pub species: Vec<(String, Vec<f64>)>,
}

/// A distance between two sets of parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Distance {
    /// Root of the sum of squares.
    Euclidean,
    /// Sum of absolute values.
    Manhattan,
    /// Frobenius norm of the parameters as a matrix of `rows` rows.
    Frobenius {
        /// The number of rows (sites).
        rows: usize,
        /// Whether the smallest distance over the orders of the rows is taken.
        permute_rows: bool,
    },
}

impl Distance {
    /// `euclidean`, `manhattan`, or `frobenius` (with `rows` rows).
    pub fn parse(name: &str, rows: Option<usize>, permute_rows: bool) -> MoptResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "euclidean" | "euclid" | "l2" => Ok(Self::Euclidean),
            "manhattan" | "l1" | "cityblock" => Ok(Self::Manhattan),
            "frobenius" => Ok(Self::Frobenius {
                rows: rows.unwrap_or(1),
                permute_rows,
            }),
            other => Err(MoptError::config(format!(
                "unknown distance '{other}' (euclidean, manhattan, frobenius)"
            ))),
        }
    }

    /// Its name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Euclidean => "euclidean",
            Self::Manhattan => "manhattan",
            Self::Frobenius { .. } => "frobenius",
        }
    }
}

/// The scale of every column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scaling {
    /// No scale.
    None,
    /// The range of the column over the species.
    Range,
    /// The standard deviation of the column over the species.
    Std,
}

impl Scaling {
    /// `none`, `range`, or `std`.
    pub fn parse(name: &str) -> MoptResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "range" => Ok(Self::Range),
            "std" | "standard_deviation" => Ok(Self::Std),
            other => Err(MoptError::config(format!(
                "unknown scaling '{other}' (none, range, std)"
            ))),
        }
    }
}

/// A species with its distance.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranked {
    /// The species.
    pub species: String,
    /// The distance.
    pub distance: f64,
    /// The scaled differences `d_k / s_k` (for the Frobenius distance with permuted rows, in
    /// the order of the rows that gave the smallest distance).
    pub differences: Vec<f64>,
    /// The norm of every row (the Frobenius distance only).
    pub row_norms: Vec<f64>,
}

/// What the name of a table begins with that is built into mopt-rs.
pub const BUILTIN: &str = "builtin:";

/// Every order of `0..n` (Heap's algorithm).
fn permutations(n: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut a: Vec<usize> = (0..n).collect();
    let mut c = vec![0; n];
    out.push(a.clone());
    let mut i = 0;
    while i < n {
        if c[i] < i {
            if i % 2 == 0 {
                a.swap(0, i);
            } else {
                a.swap(c[i], i);
            }
            out.push(a.clone());
            c[i] += 1;
            i = 0;
        } else {
            c[i] = 0;
            i += 1;
        }
    }
    out
}

impl SpeciesTable {
    /// A table, checked: every species has a value for every parameter.
    pub fn new(parameters: Vec<String>, species: Vec<(String, Vec<f64>)>) -> MoptResult<Self> {
        if parameters.is_empty() {
            return Err(MoptError::config("a table of species needs parameters"));
        }
        for (name, values) in &species {
            if values.len() != parameters.len() || values.iter().any(|v| !v.is_finite()) {
                return Err(MoptError::config(format!(
                    "species '{name}' needs {} finite values, one per parameter",
                    parameters.len()
                )));
            }
        }
        Ok(Self {
            parameters,
            species,
        })
    }

    /// Read the CSV text `text` (`species,<parameter>,...` and a line per species; empty lines
    /// and lines from `#` are skipped).
    pub fn parse(text: &str) -> MoptResult<Self> {
        let mut lines = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let header = lines
            .next()
            .ok_or_else(|| MoptError::parse("the table of species is empty"))?;
        let mut columns = header.split(',').map(|c| c.trim().trim_matches('"'));
        columns.next();
        let parameters: Vec<String> = columns.map(str::to_string).collect();
        let mut species = Vec::new();
        for line in lines {
            let mut fields = line.split(',').map(|c| c.trim().trim_matches('"'));
            let name = fields.next().unwrap_or_default().to_string();
            let values = fields
                .map(|f| {
                    f.parse::<f64>().map_err(|e| {
                        MoptError::parse(format!("species '{name}': '{f}' is not a number ({e})"))
                    })
                })
                .collect::<MoptResult<Vec<f64>>>()?;
            species.push((name, values));
        }
        Self::new(parameters, species)
    }

    /// The table `source`: one that is built into mopt-rs (`builtin:phosphines`), or a file
    /// relative to `base`.
    pub fn named(source: &str, base: &Path) -> MoptResult<Self> {
        match source.strip_prefix(BUILTIN) {
            Some(name) => Self::builtin(name)
                .map(|(table, _)| Self::parse(table))
                .unwrap_or_else(|| {
                    Err(MoptError::config(format!(
                        "no table '{name}' is built in (there is: {BUILTIN}phosphines)"
                    )))
                }),
            None => Self::read(&base.join(source)),
        }
    }

    /// The text of the built-in table `name`, and that of the parameters without one of their
    /// data each.
    fn builtin(name: &str) -> Option<(&'static str, &'static str)> {
        (name == "phosphines").then_some((
            include_str!("../model_ligand/phosphines.csv"),
            include_str!("../model_ligand/phosphines_left_out.csv"),
        ))
    }

    /// The parameters of the built-in table `source` without one of their data each; `None` for a
    /// file.
    pub fn builtin_left_out(source: &str) -> MoptResult<Option<Self>> {
        source
            .strip_prefix(BUILTIN)
            .and_then(Self::builtin)
            .map(|(_, left_out)| Self::parse(left_out))
            .transpose()
    }

    /// Read the file `path`.
    pub fn read(path: &Path) -> MoptResult<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| MoptError::config(format!("cannot read {}: {e}", path.display())))?;
        Self::parse(&text).map_err(|e| e.context(path.display().to_string()))
    }

    /// The table as CSV text (the values round-trip).
    pub fn to_csv(&self) -> String {
        let mut out = String::from("species");
        for p in &self.parameters {
            let _ = write!(out, ",{p}");
        }
        out.push('\n');
        for (name, values) in &self.species {
            out.push_str(name);
            for v in values {
                let _ = write!(out, ",{v}");
            }
            out.push('\n');
        }
        out
    }

    /// The species `name` set to `values` (added when it is new).
    pub fn set(&mut self, name: &str, values: Vec<f64>) -> MoptResult<()> {
        if values.len() != self.parameters.len() {
            return Err(MoptError::config(format!(
                "species '{name}' needs {} values",
                self.parameters.len()
            )));
        }
        match self.species.iter_mut().find(|(n, _)| n == name) {
            Some(entry) => entry.1 = values,
            None => self.species.push((name.to_string(), values)),
        }
        Ok(())
    }

    /// The scale of every column.
    pub fn scales(&self, scaling: Scaling) -> Vec<f64> {
        let n = self.species.len().max(1) as f64;
        (0..self.parameters.len())
            .map(|k| {
                let column = self.species.iter().map(|(_, v)| v[k]);
                let s = match scaling {
                    Scaling::None => 1.0,
                    Scaling::Range => {
                        let (lo, hi) = column
                            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                                (lo.min(v), hi.max(v))
                            });
                        hi - lo
                    }
                    Scaling::Std => {
                        let mean = column.clone().sum::<f64>() / n;
                        (column.map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt()
                    }
                };
                if s.is_finite() && s > 0.0 {
                    s
                } else {
                    1.0
                }
            })
            .collect()
    }

    /// The species by their distance from `point` (nearest first). `weights` are those of the
    /// parameters (`None`: 1 each).
    pub fn rank(
        &self,
        point: &[f64],
        distance: Distance,
        scaling: Scaling,
        weights: Option<&[f64]>,
    ) -> MoptResult<Vec<Ranked>> {
        let n = self.parameters.len();
        if point.len() != n || weights.is_some_and(|w| w.len() != n) {
            return Err(MoptError::config(format!(
                "the table has {n} parameters; the point has {}{}",
                point.len(),
                weights.map_or_else(String::new, |w| format!(", the weights {}", w.len()))
            )));
        }
        if weights.is_some_and(|w| w.iter().any(|v| !(v.is_finite() && *v >= 0.0))) {
            return Err(MoptError::config("the weights must not be negative"));
        }
        let weight = |k: usize| weights.map_or(1.0, |w| w[k]);
        let scales = self.scales(scaling);
        let orders = match distance {
            Distance::Frobenius { rows, permute_rows } => {
                if rows == 0 || !n.is_multiple_of(rows) {
                    return Err(MoptError::config(format!(
                        "{n} parameters do not make a matrix of {rows} rows"
                    )));
                }
                if permute_rows {
                    if rows > 8 {
                        return Err(MoptError::config(
                            "the orders of more than 8 rows are too many to try",
                        ));
                    }
                    permutations(rows)
                } else {
                    vec![(0..rows).collect()]
                }
            }
            _ => vec![vec![0]],
        };
        let mut out: Vec<Ranked> = self
            .species
            .iter()
            .map(|(name, values)| {
                let scaled =
                    |k: usize, of_species: usize| (point[k] - values[of_species]) / scales[k];
                match distance {
                    Distance::Euclidean | Distance::Manhattan => {
                        let differences: Vec<f64> = (0..n).map(|k| scaled(k, k)).collect();
                        let total = differences.iter().enumerate().map(|(k, d)| {
                            if distance == Distance::Euclidean {
                                weight(k) * d * d
                            } else {
                                weight(k) * d.abs()
                            }
                        });
                        let sum: f64 = total.sum();
                        Ranked {
                            species: name.clone(),
                            distance: if distance == Distance::Euclidean {
                                sum.sqrt()
                            } else {
                                sum
                            },
                            differences,
                            row_norms: Vec::new(),
                        }
                    }
                    Distance::Frobenius { rows, .. } => {
                        let columns = n / rows;
                        let mut best: Option<Ranked> = None;
                        for order in &orders {
                            // Row `r` of the point against row `order[r]` of the species.
                            let mut differences = Vec::with_capacity(n);
                            let mut row_norms = Vec::with_capacity(rows);
                            let mut sum = 0.0;
                            for (r, &other) in order.iter().enumerate() {
                                let mut row = 0.0;
                                for c in 0..columns {
                                    let k = r * columns + c;
                                    let d = scaled(k, other * columns + c);
                                    row += weight(k) * d * d;
                                    differences.push(d);
                                }
                                row_norms.push(row.sqrt());
                                sum += row;
                            }
                            let total = sum.sqrt();
                            if best.as_ref().is_none_or(|b| total < b.distance) {
                                best = Some(Ranked {
                                    species: name.clone(),
                                    distance: total,
                                    differences,
                                    row_norms,
                                });
                            }
                        }
                        best.unwrap_or(Ranked {
                            species: name.clone(),
                            distance: f64::NAN,
                            differences: Vec::new(),
                            row_norms: Vec::new(),
                        })
                    }
                }
            })
            .collect();
        out.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn table() -> SpeciesTable {
        SpeciesTable::parse(
            "species,well,angle\n# kJ/mol and degrees\nPMe3,1.0,118\nPPh3,2.0,145\nPtBu3,4.0,182\n",
        )
        .unwrap()
    }

    #[test]
    fn the_table_round_trips_and_is_checked() {
        let t = table();
        assert_eq!(t.parameters, ["well", "angle"]);
        assert_eq!(t.species.len(), 3);
        assert_eq!(SpeciesTable::parse(&t.to_csv()).unwrap(), t);
        assert!(SpeciesTable::parse("species,a\nx,1,2\n").is_err());
        assert!(SpeciesTable::parse("species,a\nx,one\n").is_err());
        assert!(SpeciesTable::parse("").is_err());
        let mut t = t;
        t.set("PPh3", vec![2.5, 150.0]).unwrap();
        t.set("PCy3", vec![3.0, 170.0]).unwrap();
        assert_eq!(t.species[1].1, [2.5, 150.0]);
        assert_eq!(t.species.len(), 4);
        assert!(t.set("bad", vec![1.0]).is_err());
    }

    #[test]
    fn the_species_are_ranked_by_each_distance() {
        let t = table();
        let point = [2.2, 150.0];
        // Without a scale the angle decides alone; PPh3 is 5 degrees away.
        let plain = t
            .rank(&point, Distance::Euclidean, Scaling::None, None)
            .unwrap();
        assert_eq!(plain[0].species, "PPh3");
        assert!((plain[0].distance - (0.2_f64.powi(2) + 25.0).sqrt()).abs() < 1e-12);
        // With the ranges (3 and 64) as scales.
        let ranged = t
            .rank(&point, Distance::Manhattan, Scaling::Range, None)
            .unwrap();
        assert_eq!(ranged[0].species, "PPh3");
        assert!((ranged[0].distance - (0.2 / 3.0 + 5.0 / 64.0)).abs() < 1e-12);
        assert_eq!(ranged[2].species, "PtBu3");
        // A weight of zero takes a parameter out.
        let by_well = t
            .rank(
                &[3.9, 118.0],
                Distance::Euclidean,
                Scaling::Std,
                Some(&[1.0, 0.0]),
            )
            .unwrap();
        assert_eq!(by_well[0].species, "PtBu3");
        assert!(t
            .rank(&[1.0], Distance::Euclidean, Scaling::None, None)
            .is_err());
        assert!(t
            .rank(
                &point,
                Distance::Euclidean,
                Scaling::None,
                Some(&[-1.0, 1.0])
            )
            .is_err());
    }

    #[test]
    fn the_frobenius_distance_is_that_of_a_matrix_and_can_permute_its_rows() {
        // Two sites with two constants each.
        let t = SpeciesTable::new(
            ["w1", "a1", "w2", "a2"].map(str::to_string).to_vec(),
            vec![
                ("A".to_string(), vec![1.0, 10.0, 3.0, 30.0]),
                ("B".to_string(), vec![2.0, 20.0, 2.0, 20.0]),
            ],
        )
        .unwrap();
        let point = [3.0, 30.0, 1.0, 10.0];
        let fixed = Distance::Frobenius {
            rows: 2,
            permute_rows: false,
        };
        let out = t.rank(&point, fixed, Scaling::None, None).unwrap();
        // As a matrix it is the Euclidean distance of the flattened parameters.
        let flat = t
            .rank(&point, Distance::Euclidean, Scaling::None, None)
            .unwrap();
        assert_eq!(out[0].species, flat[0].species);
        assert!((out[0].distance - flat[0].distance).abs() < 1e-12);
        assert_eq!(out[0].row_norms.len(), 2);
        // With the two sites exchanged, the point is species A itself.
        let free = Distance::Frobenius {
            rows: 2,
            permute_rows: true,
        };
        let out = t.rank(&point, free, Scaling::None, None).unwrap();
        assert_eq!(out[0].species, "A");
        assert!(out[0].distance.abs() < 1e-12);
        assert!(t
            .rank(
                &point,
                Distance::Frobenius {
                    rows: 3,
                    permute_rows: false
                },
                Scaling::None,
                None
            )
            .is_err());
        assert_eq!(permutations(3).len(), 6);
        assert_eq!(
            Distance::parse("L1", None, false).unwrap(),
            Distance::Manhattan
        );
        assert!(Distance::parse("cosine", None, false).is_err());
        assert_eq!(Scaling::parse("STD").unwrap(), Scaling::Std);
    }
}
