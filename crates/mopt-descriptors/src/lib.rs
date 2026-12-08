//! `mopt-descriptors` — molecular descriptors for mopt-rs, written so that they can be
//! differentiated in the Cartesian coordinates: geometric descriptors of rings (mean plane,
//! planarity, aromaticity indices from bond lengths, puckering), of substituents and contacts
//! (pi stacking, CH-pi, cation-pi, metal-ring), pyramidalization, the solvent-accessible area of
//! each face of a ring, and steric descriptors (cone angles, buried volume, Sterimol); and the
//! formulas of electronic descriptors on plain matrices (populations, bond orders, delocalization
//! and multicentre indices, moments, the potential at the nuclei, conceptual DFT), with the
//! one-electron integrals over Gaussian functions they need. For the viewer of mopt-rs
//! (`moledit`) also: wavefunctions read from Molden and fchk files ([`wavefunction`]) and from
//! the AIM files wfn and wfx ([`aim`]), outputs of programs (Gaussian, ORCA, xtb, VASP:
//! [`programs`], [`vasp`]), values on grids (cube, CHGCAR, LOCPOT: [`volumetric`]), the reader
//! a file needs ([`files`]), orbitals and densities on grids ([`field`]), isosurfaces
//! ([`isosurface`]), spectra drawn from the numbers of a file ([`spectra`]), the interaction
//! regions of IGM and IGMH ([`igm`]) and descriptors of the size and shape of a molecule
//! ([`shape`]).
//!
//! Descriptors of the molecule as a whole ([`registry_molecular`]): constitutional counts and
//! sums ([`constitutional`]), topological indices ([`topological`]), autocorrelations and BCUT
//! of atomic properties ([`autocorrelation`], [`properties`]) on a plain molecular graph
//! ([`graph`], evaluated by [`graph_eval`]); the size and shape of the molecule
//! ([`shape_indices`]) and the 3D-MoRSE and RDF codes ([`radial`]), differentiable; and from the
//! charges, Fukui functions and orbital energies of a calculation the charged partial surface
//! areas and charge statistics ([`cpsa`]) and further reactivity descriptors ([`reactivity`]).
//!
//! The geometric descriptors are generic over [`Real`]: `f64` gives values; mopt-rs implements
//! [`Real`] for its dual and hyper-dual numbers, so the same code gives exact gradients and
//! Hessians (for collective variables of bias potentials, `-ubias`). Every maximum, minimum or
//! cutoff of a definition has a smooth version with a parameter ([`smooth`]). The registry
//! ([`registry`]) lists every descriptor with its inputs, smoothness, derivatives, uses and
//! source. The crate depends on `libm` alone and builds for `wasm32-unknown-unknown`; it does not
//! depend on mopt-rs.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![forbid(unsafe_code)]

pub mod aim;
pub mod autocorrelation;
pub mod constitutional;
pub mod cpsa;
pub mod electronic;
pub mod elements;
pub mod error;
pub mod eval;
pub mod field;
pub mod files;
pub mod gaussian;
pub mod geometry;
pub mod graph;
pub mod graph_eval;
pub mod igm;
pub mod isosurface;
pub mod matrix;
pub mod programs;
pub mod properties;
pub mod radial;
pub mod reactivity;
pub mod real;
pub mod registry;
pub mod registry_molecular;
pub mod shape;
pub mod shape_indices;
pub mod smooth;
pub mod spectra;
pub mod sterics;
pub mod surface;
pub mod topological;
pub mod vasp;
pub mod volumetric;
pub mod wavefunction;

#[cfg(test)]
mod testing;

pub use error::{DescriptorError, Result};
pub use eval::{evaluate, evaluate_named, Structure};
pub use graph::MolGraph;
pub use graph_eval::{evaluate_graph, AtomicValues, GraphCalculator};
pub use real::{Real, V3};
pub use registry::{find, Descriptor, REGISTRY};
