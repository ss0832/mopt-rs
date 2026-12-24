//! Optimization of the constants of bias potentials (`run_biasopt`): the parts that do not
//! depend on a calculator.
//!
//! - [`objective`]: an objective or an inequality that the user writes as an expression over
//!   named quantities of the model, with its derivatives in the parameters.
//! - [`barrier`]: the minimization inside the ranges of the parameters with logarithmic
//!   barrier functions.
//! - [`domain`]: the part of the parameter space that known species fill, which such a barrier can
//!   keep the parameters in.
//! - [`species`]: the table of the constants that stand for chemical species, and the
//!   assignment of optimized constants to the nearest species by a distance.
//!
//! The model itself (the stationary points of a surface with bias potentials, re-optimized at
//! every set of constants, with the exact derivatives of `pes::bias_response`) is assembled by
//! the command, `cli::biasopt`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

pub mod barrier;
pub mod domain;
pub mod objective;
pub mod species;

pub use barrier::{minimize, BarrierIteration, BarrierResult, BarrierSettings, Evaluation, Sample};
pub use domain::Domain;
pub use objective::{Expression, ExpressionValue, Quantity};
pub use species::{Distance, Ranked, Scaling, SpeciesTable};
