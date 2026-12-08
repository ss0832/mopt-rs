//! Objectives of the optimization of the constants of bias potentials: an expression that the
//! user writes over named quantities of the model (the energy of a stationary point with and
//! without the bias, a distance of an optimized structure, a population of a kinetic network),
//! with its derivatives in the parameters by the chain rule.
//!
//! A quantity `Q_a(p)` comes with `dQ_a/dp` and, where the model has it exactly, with
//! `d^2 Q_a / dp dp'`. An expression `f(Q)` is differentiated in `Q` exactly (hyper-dual
//! numbers through its own code), so that
//!
//! - `df/dp = sum_a df/dQ_a dQ_a/dp`,
//! - `d^2 f / dp dp' = sum_ab d^2 f / dQ_a dQ_b dQ_a/dp dQ_b/dp' + sum_a df/dQ_a d^2 Q_a / dp dp'`,
//!   exact when every quantity that the expression uses has its second derivatives; otherwise
//!   the Hessian is not given and the optimizer builds one from the gradients.
//!
//! The expression is free: a barrier `E_ts - E_reactant`, the square of its distance from a
//! target, a ratio of two populations `pop_a / pop_b` or its logarithm (a selectivity), a
//! weighted sum of several. The same kind of expression states an inequality `c(Q) <= 0`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{Col, Mat};

use crate::error::{MoptError, MoptResult};
use crate::math::ad::eval_value_grad_hessian;
use crate::pes::bias::VariableExpression;

/// A named quantity of the model at the current parameters.
#[derive(Debug, Clone)]
pub struct Quantity {
    /// Its name in the expressions.
    pub name: String,
    /// Its value (atomic units; populations and ratios without unit).
    pub value: f64,
    /// `dQ/dp` over the parameters.
    pub gradient: Col<f64>,
    /// `d^2 Q / dp dp'`, where the model has it exactly.
    pub hessian: Option<Mat<f64>>,
}

/// An expression at the current parameters.
#[derive(Debug, Clone)]
pub struct ExpressionValue {
    /// The value.
    pub value: f64,
    /// Its gradient in the parameters.
    pub gradient: Col<f64>,
    /// Its Hessian in the parameters, when every quantity it uses has one.
    pub hessian: Option<Mat<f64>>,
}

/// An expression over named quantities.
#[derive(Debug, Clone)]
pub struct Expression {
    expr: VariableExpression,
    names: Vec<String>,
}

impl Expression {
    /// Parse `source` over the quantities called `names` (the grammar of `-ubias` without
    /// geometry: numbers, `+ - * / ^`, `exp`, `ln`, `sqrt`, `abs`, `min`, `max`, ..., the unit
    /// factors `kcalmol`, `kjmol`, `ev`, `ang`, `deg`).
    pub fn parse(source: &str, names: &[String]) -> MoptResult<Self> {
        Ok(Self {
            expr: VariableExpression::parse_named(source, names)?,
            names: names.to_vec(),
        })
    }

    /// The expression as written.
    pub fn source(&self) -> &str {
        self.expr.source()
    }

    /// The value and the derivatives in the parameters from `quantities` (in the order of the
    /// names the expression was parsed with).
    pub fn evaluate(&self, quantities: &[Quantity]) -> MoptResult<ExpressionValue> {
        if quantities.len() != self.names.len()
            || quantities
                .iter()
                .zip(&self.names)
                .any(|(q, n)| q.name != *n)
        {
            return Err(MoptError::config(format!(
                "the expression '{}' was parsed for other quantities than those given",
                self.source()
            )));
        }
        let values: Vec<f64> = quantities.iter().map(|q| q.value).collect();
        let (value, df, d2f) = eval_value_grad_hessian(&values, None, |q| self.expr.value(q, 0));
        if !value.is_finite() || df.iter().any(|v| !v.is_finite()) {
            return Err(MoptError::calc(format!(
                "the expression '{}' is not finite at the current quantities",
                self.source()
            )));
        }
        let count = quantities.first().map_or(0, |q| q.gradient.nrows());
        let mut gradient = Col::<f64>::zeros(count);
        for (a, q) in quantities.iter().enumerate() {
            if df[a] != 0.0 {
                gradient += &q.gradient * faer::Scale(df[a]);
            }
        }
        // The quantities the expression depends on (to first or second order).
        let used = |a: usize| df[a] != 0.0 || (0..values.len()).any(|b| d2f[(a, b)] != 0.0);
        let exact = quantities
            .iter()
            .enumerate()
            .all(|(a, q)| !used(a) || q.hessian.is_some());
        let hessian = exact.then(|| {
            let mut h = Mat::<f64>::zeros(count, count);
            for (a, qa) in quantities.iter().enumerate() {
                if let Some(second) = qa.hessian.as_ref().filter(|_| df[a] != 0.0) {
                    h += second * faer::Scale(df[a]);
                }
                for (b, qb) in quantities.iter().enumerate() {
                    let c = d2f[(a, b)];
                    if c == 0.0 {
                        continue;
                    }
                    for i in 0..count {
                        for j in 0..count {
                            h[(i, j)] += c * qa.gradient[i] * qb.gradient[j];
                        }
                    }
                }
            }
            h
        });
        Ok(ExpressionValue {
            value,
            gradient,
            hessian,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn quantity(name: &str, value: f64, gradient: [f64; 2], hessian: Option<[f64; 4]>) -> Quantity {
        Quantity {
            name: name.to_string(),
            value,
            gradient: Col::from_fn(2, |i| gradient[i]),
            hessian: hessian.map(|h| Mat::from_fn(2, 2, |i, j| h[2 * i + j])),
        }
    }

    /// `Q_a = p0^2 p1`, `Q_b = p0 + 3 p1` at `p = (1.2, 0.7)`, and `f = ln(Q_a / Q_b) + Q_a^2`.
    #[test]
    fn the_chain_rule_gives_the_gradient_and_the_hessian() {
        let (p0, p1) = (1.2_f64, 0.7_f64);
        let names = vec!["a".to_string(), "b".to_string()];
        let qa = quantity(
            "a",
            p0 * p0 * p1,
            [2.0 * p0 * p1, p0 * p0],
            Some([2.0 * p1, 2.0 * p0, 2.0 * p0, 0.0]),
        );
        let qb = quantity("b", p0 + 3.0 * p1, [1.0, 3.0], Some([0.0; 4]));
        let e = Expression::parse("ln(a / b) + a^2", &names).unwrap();
        let out = e.evaluate(&[qa.clone(), qb.clone()]).unwrap();
        let f = |p0: f64, p1: f64| {
            let (a, b) = (p0 * p0 * p1, p0 + 3.0 * p1);
            (a / b).ln() + a * a
        };
        assert!((out.value - f(p0, p1)).abs() < 1e-14);
        let h = 1e-5;
        let g0 = (f(p0 + h, p1) - f(p0 - h, p1)) / (2.0 * h);
        let g1 = (f(p0, p1 + h) - f(p0, p1 - h)) / (2.0 * h);
        assert!((out.gradient[0] - g0).abs() < 1e-8);
        assert!((out.gradient[1] - g1).abs() < 1e-8);
        let hess = out.hessian.unwrap();
        let h00 = (f(p0 + h, p1) - 2.0 * f(p0, p1) + f(p0 - h, p1)) / (h * h);
        let h01 = (f(p0 + h, p1 + h) - f(p0 + h, p1 - h) - f(p0 - h, p1 + h) + f(p0 - h, p1 - h))
            / (4.0 * h * h);
        assert!((hess[(0, 0)] - h00).abs() < 1e-4, "{}", hess[(0, 0)]);
        assert!((hess[(0, 1)] - h01).abs() < 1e-4, "{}", hess[(0, 1)]);
        assert!((hess[(0, 1)] - hess[(1, 0)]).abs() < 1e-12);
        // Without the second derivatives of a quantity that is used, no Hessian.
        let mut bare = qa;
        bare.hessian = None;
        assert!(e
            .evaluate(&[bare.clone(), qb.clone()])
            .unwrap()
            .hessian
            .is_none());
        // A quantity that the expression does not use need not have them.
        let only_b = Expression::parse("b^2", &names).unwrap();
        assert!(only_b.evaluate(&[bare, qb]).unwrap().hessian.is_some());
    }

    #[test]
    fn other_quantities_and_bad_values_are_refused() {
        let names = vec!["a".to_string()];
        let e = Expression::parse("ln(a)", &names).unwrap();
        let wrong = quantity("b", 1.0, [0.0, 0.0], None);
        assert!(e.evaluate(&[wrong]).is_err());
        let negative = quantity("a", -1.0, [0.0, 0.0], None);
        assert!(e.evaluate(&[negative]).is_err());
        assert!(Expression::parse("a + unknown", &names).is_err());
        assert!(Expression::parse("a", &["pi".to_string()]).is_err());
    }
}
