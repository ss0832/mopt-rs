//! The error type of the chemistry layer.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt;

/// What went wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChemError {
    /// A SMILES string that cannot be read: the byte position and what is wrong there.
    Smiles {
        /// The byte position in the string.
        position: usize,
        /// What is wrong.
        message: String,
    },
    /// No Kekule form of the aromatic bonds.
    Kekule(String),
    /// Input that does not describe a structure (counts, indices, elements).
    Input(String),
    /// No 3D structure could be built.
    Embed(String),
    /// The force field cannot treat the structure (an atom without parameters).
    ForceField(String),
    /// A structure edit that cannot be done as asked.
    Edit(String),
}

impl fmt::Display for ChemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Smiles { position, message } => {
                write!(f, "SMILES: {message} (at character {})", position + 1)
            }
            Self::Kekule(m) => write!(f, "aromatic bonds: {m}"),
            Self::Input(m) => write!(f, "input: {m}"),
            Self::Embed(m) => write!(f, "3D structure: {m}"),
            Self::ForceField(m) => write!(f, "UFF: {m}"),
            Self::Edit(m) => write!(f, "edit: {m}"),
        }
    }
}

impl std::error::Error for ChemError {}
