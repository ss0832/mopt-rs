//! Analysis of computed results: rate constants and energy decompositions, maps of a
//! series of structures in few dimensions, dynamic modes of an optimization, free-energy
//! profiles of umbrella sampling, and the analysis of molecular dynamics trajectories.
//!
//! MultiOptPy: `optimization.py:EDEELHandler` (energy decompositions) and `PESAnalyzer/`
//! (`cmds_analysis.py`, `pca_analysis.py`, `koopman_analysis.py`).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

// Time correlation functions, spectra, transport coefficients.
pub mod correlation;
pub mod descriptors;
pub mod diabatic;
// Disconnectivity graphs and lowest-barrier paths of networks of minima.
pub mod disconnectivity;
// Maps of points in a plane from their distances: t-SNE, UMAP, GTM.
pub mod embedding;
// The rate formulas of electron transfer live in the kinetics (they are rate theories there).
pub use crate::kinetics::rate::electron_transfer;
// Free-energy profiles of umbrella sampling.
pub mod free_energy;
// Geometric and steric descriptors (mopt-descriptors) on the inputs of the bond graph.
pub mod geometric_descriptors;
// Force-directed places of the nodes of a graph for drawings.
pub mod graph_layout;
pub mod koopman;
// Transition path theory, PCCA+, clusters by barriers, energetic span of networks of minima.
pub mod network_kinetics;
pub mod orbitals;
pub mod path_map;
// ReSPer coordinates of new structures (Gower's projection) and their pre-images.
pub mod resper;
// Analysis of molecular dynamics trajectories.
pub mod trajectory;
