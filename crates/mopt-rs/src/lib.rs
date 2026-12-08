//! `mopt-rs` — minima, saddle points and reaction paths of molecules and periodic systems,
//! reaction-network mapping, and kinetics.
//!
//! MultiOptPy: the package as a whole (its commands and settings files are read as they are);
//! the counterpart of every module is named in the header of its file.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! Built strictly under `#![forbid(unsafe_code)]`, providing:
//! - Pure-Rust forward-mode `Dual` and `HyperDual` automatic differentiation
//! - Generic N-layer `OniomCalculator` with analytical link-atom Jacobians and second derivatives
//! - First-class Periodic Boundary Conditions (`PeriodicCell`), including periodic bias potentials
//! - Pluggable optimizer (`OptimizerRegistry`) and reaction path (`PathMethodRegistry`) engines
//! - Variational Direct MaxFlux (`DMF`), `DE-GSM` / `SE-GSM`, `FSM`, `DS-AFIR`, `BITSS`, `iEIP`, `NEB`
//! - Enhanced `IRC` with hypersphere constrained optimization and high-precision `LQA`
//! - Automated TS search (`AutoTS` v1/v2) and reaction network exploration (`ReactionNetworkMapper`)

#![forbid(unsafe_code)]
#![allow(dead_code)]

pub mod analysis;
pub mod cli;
pub mod coord;
pub mod core_infra;
pub mod domain;
pub mod error;
pub mod io;
pub mod irc;
pub mod kinetics;
pub mod math;
pub mod mcp;
pub mod md;
pub mod model_hessian;
pub mod opt;
pub mod parameters;
pub mod path;
pub mod pes;
pub mod vib;
pub mod workflow;

/// The chemistry layer (crate `mopt-chem`): SMILES, perception, 3D structures, UFF, structure
/// edits and descriptors (`docs/source/chemistry.md`).
pub use mopt_chem as chem;

/// The descriptors differentiable in the coordinates and the formulas of the electronic ones
/// (crate `mopt-descriptors`, `docs/source/descriptor_catalogue.md`).
pub use mopt_descriptors as descriptor_formulas;

/// Crate version string.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
