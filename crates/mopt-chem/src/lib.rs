//! `mopt-chem` — the chemistry layer of mopt-rs: SMILES, perception, 3D structures, UFF, and
//! structure edits, with no dependency but `libm`, so that it also builds for WebAssembly.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![forbid(unsafe_code)]

pub mod build;
pub mod descriptors;
pub mod edit;
pub mod element;
pub mod error;
pub mod fragments;
pub mod geom;
pub mod groups;
pub mod mol;
pub mod perceive;
pub mod rings;
mod rng;
pub mod smiles;
pub mod uff;

pub use error::ChemError;
pub use mol::{Atom, Bond, BondOrder, CisTrans, Molecule, Tetrahedral, IMPLICIT};
