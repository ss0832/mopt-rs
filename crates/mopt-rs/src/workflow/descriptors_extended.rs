//! The descriptors `run_descriptors -desc ...` adds to the electronic ones of
//! [`crate::workflow::descriptors`]: the geometric and steric descriptors of the crate
//! `mopt-descriptors` on the inputs of the bond graph or on given atoms
//! ([`crate::analysis::geometric_descriptors`]), with exact gradients on request; and further
//! electronic descriptors from the orbitals of the structure: spin populations, delocalization
//! indices, the multicentre indices of the rings (I_ring, MCI, AV1245, AVmin, PDI, FLU), the
//! dipole and quadrupole moments and the electrostatic potential at the nuclei.
//!
//! **Descriptors of the molecule as a whole** (`mopt_descriptors::registry_molecular`): those
//! of the bond graph (constitutional, topological, autocorrelations, BCUT;
//! [`mopt_descriptors::graph_eval`] on the graph of
//! [`crate::analysis::geometric_descriptors::molecular_graph`]; the counts mopt-chem already
//! gives, heavy atoms, molecular weight, rings, aromatic rings and the fraction of sp3 carbons,
//! from `mopt_chem::descriptors`), from the structure alone and without derivatives; those of
//! the size and shape and the MoRSE and RDF codes as the geometric ones, on all atoms, with exact
//! derivatives; and electronic ones: from the Mulliken and Loewdin charges and the orbital
//! energies of `N` (autocorrelations, BCUT, the MoRSE code of the Loewdin charges, charge
//! statistics, Koopmans' descriptors, the orbitals next to the frontier ones), differentiated by
//! central differences like the other electronic ones; and from the ions and the solvent-accessible
//! areas (the autocorrelations and BCUT of the condensed Fukui functions, the vertical reactivity
//! descriptors, the local softnesses and philicities, the charged partial surface areas of the
//! Loewdin charges with the areas of the point method of Shrake and Rupley, [`CPSA_POINTS`]
//! points per atom, the radii of the geometric descriptors and a probe of 1.4 Angstrom), not
//! differentiated.
//!
//! **Moments and potentials.** Where the orbitals come with their Gaussian basis (the built-in
//! methods) the integrals over it are those of `mopt_descriptors::gaussian`; they are used only if
//! they reproduce the overlap the calculator hands out (to `1e-6`), and the core charges are the
//! electrons of the neutral atoms in the basis (all electrons, or the valence electrons of a
//! valence basis: then the potential at a nucleus is that of the valence density and the other
//! cores). Without a basis the moments are those of the Loewdin charges as point charges (the
//! row says so) and there is no potential at the nuclei. The origin is the centre of the core
//! charges.
//!
//! **Coordinate derivatives.** Those of the geometric and steric descriptors are exact
//! (automatic differentiation); those of the electronic ones are central differences of whole
//! calculations of the structure `N` at steps of [`FD_STEP_BOHR`] (the descriptors of conceptual
//! DFT, which need the ions as well, are not differentiated).
//!
//! Files ([`write_extended`]): `descriptors_extended.csv` (`name,atoms,component,value,unit,
//! value_au,unit_au,method`; atoms from 1, a space between atoms and `;` between inputs),
//! `descriptors_extended.json` (the same rows, the parameters and what was not computed), and with
//! gradients `descriptors_gradients.csv` (`name,atoms,component,atom,dx,dy,dz,method`, atomic
//! units per Bohr).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.4.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use mopt_descriptors::electronic as formulas;
use mopt_descriptors::gaussian::{integrals, Operator, Shell};
use mopt_descriptors::graph::MolGraph;
use mopt_descriptors::graph_eval::{AtomicValues, GraphCalculator};
use mopt_descriptors::registry::{Class, Descriptor, Unit, REGISTRY};

use crate::analysis::descriptors::{
    atoms_of, delocalization_matrix, lowdin_populations, orthogonal_spin_densities,
    spin_populations, to_matrix, total_density,
};
use crate::analysis::geometric_descriptors::{
    auto_tasks, bond_graph, evaluate_task, molecular_graph, parse_rings, parse_task,
    vdw_radius_bohr, Task,
};
use crate::core_infra::json::JsonValue;
use crate::core_infra::log::Logger;
use crate::domain::{AtomId, EvalRequest, MolecularSystem, Orbitals, Units};
use crate::error::{MoptError, MoptResult};
use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};
use crate::workflow::descriptors::{reference_electrons, Descriptors};

/// The step of the central differences of the electronic descriptors (Bohr).
pub const FD_STEP_BOHR: f64 = 5e-3;
/// Pairs with a delocalization index below this are not written.
pub const DELOCALIZATION_THRESHOLD: f64 = 0.05;
/// Points per atom of the solvent-accessible areas of the charged partial surface areas.
pub const CPSA_POINTS: usize = 1000;
/// The radius of the solvent probe of those areas, Angstrom.
pub const CPSA_PROBE_ANGSTROM: f64 = 1.4;

/// `positions` about their centroid in the frame of their principal axes: the eigenvectors of
/// their second moments, the largest moment first, each of the first two turned to the side of
/// its positive third moment, the third making the frame right-handed. A turned or moved
/// molecule has the same coordinates in it (but for axes of equal moments, and the sign of an
/// axis whose third moment is zero, which a symmetry of the molecule then maps onto itself).
fn principal_frame(positions: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let n = positions.len();
    let mut c = [0.0; 3];
    for p in positions {
        for k in 0..3 {
            c[k] += p[k] / n.max(1) as f64;
        }
    }
    let d: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| [p[0] - c[0], p[1] - c[1], p[2] - c[2]])
        .collect();
    if n < 2 {
        return d;
    }
    let m = faer::Mat::from_fn(3, 3, |i, j| d.iter().map(|q| q[i] * q[j]).sum::<f64>());
    let Ok((values, vectors)) = crate::math::linalg::symmetric_eigen(&m) else {
        return d;
    };
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let mut axes: Vec<[f64; 3]> = order
        .iter()
        .map(|&k| [vectors[(0, k)], vectors[(1, k)], vectors[(2, k)]])
        .collect();
    for ax in axes.iter_mut().take(2) {
        let third: f64 = d
            .iter()
            .map(|q| (q[0] * ax[0] + q[1] * ax[1] + q[2] * ax[2]).powi(3))
            .sum();
        if third < 0.0 {
            for v in ax.iter_mut() {
                *v = -*v;
            }
        }
    }
    let (a, b) = (axes[0], axes[1]);
    axes[2] = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    d.iter()
        .map(|q| [0, 1, 2].map(|k| q[0] * axes[k][0] + q[1] * axes[k][1] + q[2] * axes[k][2]))
        .collect()
}

/// The electronic descriptors computed here (the others are those of
/// [`crate::workflow::descriptors`]).
const EXTENDED_ELECTRONIC: &[&str] = &[
    "mulliken_spin",
    "loewdin_spin",
    "delocalization_index",
    "ring_index",
    "mci",
    "pdi",
    "flu",
    "av1245",
    "avmin",
    "dipole",
    "quadrupole",
    "esp_nucleus",
];

/// What `-desc` and its companions ask for.
#[derive(Debug, Clone, Default)]
pub struct ExtendedOptions {
    /// The geometric and steric descriptors on the inputs of the bond graph.
    pub geometric: Vec<&'static Descriptor>,
    /// The further electronic descriptors.
    pub electronic: Vec<&'static Descriptor>,
    /// The descriptors of the bond graph (constitutional, topological, autocorrelations, BCUT).
    pub graph: Vec<&'static Descriptor>,
    /// The electronic descriptors of the molecule as a whole (charges, Fukui functions, orbital
    /// energies, charged partial surface areas).
    pub molecular: Vec<&'static Descriptor>,
    /// Rings given instead of those of the bond graph (atoms from 0, in order).
    pub rings: Option<Vec<Vec<usize>>>,
    /// Descriptors on given inputs.
    pub explicit: Vec<Task>,
    /// Bonds `(A, B)` for Sterimol.
    pub sterimol: Vec<(usize, usize)>,
    /// Parameters `(name or descriptor.name, value)` in atomic units.
    pub params: Vec<(String, f64)>,
    /// Write the coordinate gradients.
    pub gradients: bool,
    /// The reference delocalization indices of FLU by the elements of the bond.
    pub flu_references: Vec<((u8, u8), f64)>,
    /// Print the registry.
    pub list: bool,
    /// Descriptors that `-desc` names one by one, not by their class.
    pub named: Vec<&'static Descriptor>,
    /// Descriptors named in `-desc` that the files of `run_descriptors` hold in any case.
    pub always: Vec<&'static Descriptor>,
}

/// The file of [`crate::workflow::descriptors::write_descriptors`] with the descriptor `d`.
fn file_of(d: &Descriptor) -> &'static str {
    if d.name.ends_with("bond_order") {
        "descriptors_bonds.csv"
    } else {
        "descriptors_atoms.csv"
    }
}

fn element_number(symbol: &str) -> MoptResult<u8> {
    crate::domain::Element::parse_token(symbol.trim()).map(|e| e.atomic_number())
}

impl ExtendedOptions {
    /// The options from the words of `-desc`, `-desc_rings`, `-desc_on`, `-desc_sterimol`,
    /// `-desc_param`, `-desc_gradients` and `-flu_ref`.
    pub fn parse(
        desc: &[String],
        rings: &str,
        on: &[String],
        sterimol: &[String],
        params: &[String],
        gradients: bool,
        flu: &[String],
    ) -> MoptResult<Self> {
        let mut out = Self {
            gradients,
            ..Self::default()
        };
        let geometry_classes = [
            Class::Ring,
            Class::Aromaticity,
            Class::Puckering,
            Class::Substituent,
            Class::Stacking,
            Class::Contact,
            Class::MetalRing,
            Class::Pyramidalization,
            Class::Surface,
        ];
        fn add(d: &'static Descriptor, out: &mut ExtendedOptions) {
            if d.class.graph() {
                if !out.graph.contains(&d) {
                    out.graph.push(d);
                }
            } else if d.class.electronic() && d.class.molecular() {
                if !out.molecular.contains(&d) {
                    out.molecular.push(d);
                }
            } else if d.class.electronic() {
                if EXTENDED_ELECTRONIC.contains(&d.name) && !out.electronic.contains(&d) {
                    out.electronic.push(d);
                }
            } else if !out.geometric.contains(&d) {
                out.geometric.push(d);
            }
        }
        for word in desc.iter().flat_map(|w| w.split(',')) {
            let w = word.trim();
            if w.is_empty() || w == "none" {
                continue;
            }
            let chosen: Vec<&'static Descriptor> = match w {
                "list" => {
                    out.list = true;
                    continue;
                }
                "all" => REGISTRY.iter().collect(),
                "geometry" => REGISTRY
                    .iter()
                    .filter(|d| geometry_classes.contains(&d.class))
                    .collect(),
                "sterics" => REGISTRY
                    .iter()
                    .filter(|d| d.class == Class::Sterics)
                    .collect(),
                "electronic" => REGISTRY.iter().filter(|d| d.class.electronic()).collect(),
                other => {
                    let by_class: Vec<&'static Descriptor> = REGISTRY
                        .iter()
                        .filter(|d| d.class.label() == other)
                        .collect();
                    if !by_class.is_empty() {
                        by_class
                    } else {
                        let d = mopt_descriptors::find(other).ok_or_else(|| {
                            MoptError::config(format!(
                                "-desc: '{other}' is no descriptor, class or group (all, \
                                 geometry, sterics, electronic, list; run_descriptors -desc \
                                 list prints them)"
                            ))
                        })?;
                        if d.class.electronic()
                            && !d.class.molecular()
                            && !EXTENDED_ELECTRONIC.contains(&d.name)
                        {
                            // Written by run_descriptors in any case.
                            if !out.always.contains(&d) {
                                out.always.push(d);
                            }
                            continue;
                        }
                        out.named.push(d);
                        vec![d]
                    }
                }
            };
            for d in chosen {
                add(d, &mut out);
            }
        }
        let rings = rings.trim();
        if !rings.is_empty() && rings != "auto" {
            out.rings = Some(parse_rings(rings)?);
        }
        out.explicit = on
            .iter()
            .map(|t| parse_task(t))
            .collect::<MoptResult<Vec<_>>>()?;
        if let Some(t) = out
            .explicit
            .iter()
            .find(|t| t.descriptor.class.electronic())
        {
            return Err(MoptError::config(format!(
                "-desc_on: {} is electronic; give it with -desc (it applies to every atom, pair \
                 or ring)",
                t.descriptor.name
            )));
        }
        if let Some(t) = out.explicit.iter().find(|t| t.descriptor.class.graph()) {
            return Err(MoptError::config(format!(
                "-desc_on: {} is a descriptor of the bond graph of the whole molecule; give it \
                 with -desc",
                t.descriptor.name
            )));
        }
        for b in sterimol {
            let (a, c) = b.split_once('-').ok_or_else(|| {
                MoptError::config(format!("-desc_sterimol: '{b}' is not a bond A-B (from 1)"))
            })?;
            let num = |s: &str| -> MoptResult<usize> {
                s.trim()
                    .parse::<usize>()
                    .ok()
                    .filter(|&v| v >= 1)
                    .map(|v| v - 1)
                    .ok_or_else(|| {
                        MoptError::config(format!("-desc_sterimol: '{b}': atoms start at 1"))
                    })
            };
            out.sterimol.push((num(a)?, num(c)?));
        }
        for p in params {
            let (k, v) = p.split_once('=').ok_or_else(|| {
                MoptError::config(format!("-desc_param: '{p}' is not NAME=VALUE"))
            })?;
            let v: f64 = v
                .trim()
                .parse()
                .ok()
                .filter(|v: &f64| v.is_finite())
                .ok_or_else(|| MoptError::config(format!("-desc_param: '{p}': not a number")))?;
            out.params.push((k.trim().to_string(), v));
        }
        for f in flu {
            let (pair, v) = f.split_once('=').ok_or_else(|| {
                MoptError::config(format!("-flu_ref: '{f}' is not A-B=VALUE (e.g. C-C=1.39)"))
            })?;
            let (a, b) = pair
                .split_once('-')
                .ok_or_else(|| MoptError::config(format!("-flu_ref: '{f}' is not A-B=VALUE")))?;
            let v: f64 = v
                .trim()
                .parse()
                .ok()
                .filter(|v: &f64| *v > 0.0)
                .ok_or_else(|| {
                    MoptError::config(format!("-flu_ref: '{f}': not a positive number"))
                })?;
            let (za, zb) = (element_number(a)?, element_number(b)?);
            out.flu_references.push(((za.min(zb), za.max(zb)), v));
        }
        Ok(out)
    }

    /// Whether anything beyond the descriptors of [`crate::workflow::descriptors`] is asked.
    pub fn any(&self) -> bool {
        !self.geometric.is_empty()
            || !self.electronic.is_empty()
            || !self.explicit.is_empty()
            || !self.graph.is_empty()
            || !self.molecular.is_empty()
    }

    /// Lines that say in which file the descriptors of [`Self::always`] are.
    pub fn where_written(&self) -> Vec<String> {
        self.always
            .iter()
            .map(|d| {
                format!(
                    "-desc {}: in {}, which is written in any case",
                    d.name,
                    file_of(d)
                )
            })
            .collect()
    }

    fn wants(&self, name: &str) -> bool {
        self.electronic
            .iter()
            .chain(&self.molecular)
            .any(|d| d.name == name)
    }

    /// Whether a molecular electronic descriptor that the differences follow is asked.
    fn wants_charge_based(&self) -> bool {
        self.molecular.iter().any(|d| charge_based(d))
    }
}

/// One value.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// The descriptor.
    pub name: String,
    /// Its inputs (atoms from 1).
    pub atoms: String,
    /// The component (empty for a scalar).
    pub component: String,
    /// The value in atomic units.
    pub value: f64,
    /// Its unit.
    pub unit: Unit,
    /// How it was computed.
    pub method: String,
}

impl Row {
    fn key(&self) -> String {
        format!("{}|{}|{}", self.name, self.atoms, self.component)
    }
}

/// The gradient of one value over the atoms it depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientRow {
    /// The value it belongs to ([`Row::name`], [`Row::atoms`], [`Row::component`]).
    pub of: (String, String, String),
    /// The atom (from 0) and its derivatives (atomic units per Bohr).
    pub atoms: Vec<(usize, [f64; 3])>,
    /// `AD` or `finite differences`.
    pub method: String,
}

/// The values of the extended descriptors of one structure.
#[derive(Debug, Clone, Default)]
pub struct Extended {
    /// The values.
    pub rows: Vec<Row>,
    /// Their gradients, where asked.
    pub gradients: Vec<GradientRow>,
    /// What was not computed, and why.
    pub missing: Vec<String>,
    /// The parameters used.
    pub params: Vec<(String, f64)>,
}

/// Whether the electronic descriptor `d` of the molecule comes from the charges and orbital
/// energies of `N` alone (differentiated by central differences; module text).
fn charge_based(d: &Descriptor) -> bool {
    match d.class {
        Class::ElectronicAutocorrelation | Class::ElectronicBcut => {
            d.name.ends_with("_mulliken") || d.name.ends_with("_loewdin")
        }
        Class::ElectronicMorse | Class::ChargeStatistics => true,
        Class::Reactivity => {
            d.name.starts_with("koopmans_")
                || d.name.starts_with("homo_minus")
                || d.name.starts_with("lumo_plus")
        }
        _ => false,
    }
}

/// Rows of the components `v` of `d` on `atoms` (finite ones; the others noted as not defined).
fn push_rows(
    out: &mut Extended,
    d: &Descriptor,
    atoms: String,
    v: Result<Vec<f64>, String>,
    method: &str,
) {
    match v {
        Ok(values) => {
            let mut undefined = Vec::new();
            for (k, x) in values.iter().enumerate() {
                let component = d.components.get(k).copied().unwrap_or("");
                if x.is_finite() {
                    out.rows.push(Row {
                        name: d.name.to_string(),
                        atoms: atoms.clone(),
                        component: component.to_string(),
                        value: *x,
                        unit: d.unit,
                        method: method.to_string(),
                    });
                } else {
                    undefined.push(component);
                }
            }
            if !undefined.is_empty() {
                let what = if d.scalar() {
                    String::new()
                } else {
                    format!(" [{}]", undefined.join(", "))
                };
                out.missing
                    .push(format!("{}{what}: not defined for this structure", d.name));
            }
        }
        Err(why) => out.missing.push(if atoms.is_empty() {
            format!("{}: {why}", d.name)
        } else {
            format!("{} ({atoms}): {why}", d.name)
        }),
    }
}

/// The descriptors of the bond graph `selected` of `sys` into `out`.
fn graph_rows(sys: &MolecularSystem, selected: &[&'static Descriptor], out: &mut Extended) {
    let (mol, g) = match molecular_graph(sys) {
        Ok(x) => x,
        Err(e) => {
            out.missing
                .push(format!("the descriptors of the bond graph: {e}"));
            return;
        }
    };
    let calc = match GraphCalculator::new(&g) {
        Ok(c) => c,
        Err(e) => {
            out.missing
                .push(format!("the descriptors of the bond graph: {e}"));
            return;
        }
    };
    let chem = mopt_chem::descriptors::descriptors(&mol);
    for d in selected {
        let v = match d.name {
            "heavy_atom_count" => Ok(vec![chem.heavy_atoms as f64]),
            "molecular_weight" => Ok(vec![chem.molecular_weight]),
            "ring_count" => Ok(vec![chem.rings as f64]),
            "aromatic_ring_count" => Ok(vec![chem.aromatic_rings as f64]),
            "fraction_sp3" => Ok(vec![chem.fraction_sp3]),
            _ => calc
                .evaluate(d, &AtomicValues::default())
                .map_err(|e| e.to_string()),
        };
        push_rows(out, d, String::new(), v, "graph");
    }
}

/// The occupied orbital energies (descending) and the empty ones (ascending) of `o`, by the
/// rule of [`Orbitals::frontier`].
fn orbital_ladder(o: &Orbitals) -> (Vec<f64>, Vec<f64>) {
    let mut occupied = Vec::new();
    let mut empty = Vec::new();
    let mut take = |energies: &[f64], occupations: &[f64], capacity: f64| {
        for (e, n) in energies.iter().zip(occupations) {
            if *n > 0.5 * capacity {
                occupied.push(*e);
            } else {
                empty.push(*e);
            }
        }
    };
    match (&o.spinors, &o.beta) {
        (Some(s), _) => take(&s.energies, &s.occupations, 1.0),
        (None, Some(beta))
            if beta.energies == o.alpha.energies && beta.coefficients == o.alpha.coefficients =>
        {
            let both: Vec<f64> = o
                .alpha
                .occupations
                .iter()
                .zip(&beta.occupations)
                .map(|(a, b)| a + b)
                .collect();
            take(&o.alpha.energies, &both, 1.0);
        }
        (None, Some(beta)) => {
            take(&o.alpha.energies, &o.alpha.occupations, 1.0);
            take(&beta.energies, &beta.occupations, 1.0);
        }
        (None, None) => take(&o.alpha.energies, &o.alpha.occupations, 2.0),
    }
    occupied.sort_by(|a, b| b.total_cmp(a));
    empty.sort_by(f64::total_cmp);
    (occupied, empty)
}

/// The Mulliken and Loewdin charges of `o` at `sys`.
fn charges_of(
    o: &Orbitals,
    sys: &MolecularSystem,
) -> (Result<Vec<f64>, String>, Result<Vec<f64>, String>) {
    let reference = reference_electrons(o, sys);
    let minus = |p: Vec<f64>| -> Result<Vec<f64>, String> {
        let z = reference.as_ref().map_err(Clone::clone)?;
        if z.len() != p.len() {
            return Err(format!(
                "electrons of {} atoms for populations of {}",
                z.len(),
                p.len()
            ));
        }
        Ok(z.iter().zip(&p).map(|(a, b)| a - b).collect())
    };
    let mulliken = o
        .mulliken()
        .ok_or_else(|| {
            "the calculator does not say which atom each atomic orbital is on".to_string()
        })
        .and_then(|p| minus(p.iter().map(|(n, _)| *n).collect()));
    let loewdin = lowdin_populations(o)
        .map_err(|e| e.to_string())
        .and_then(minus);
    (mulliken, loewdin)
}

/// The molecular electronic descriptors of the charges and orbital energies of `o` at `sys`
/// (those [`charge_based`] selects), with the bond graph `graph`.
fn charge_rows(
    sys: &MolecularSystem,
    o: &Orbitals,
    graph: Option<&MolGraph>,
    options: &ExtendedOptions,
    out: &mut Extended,
) {
    let (mulliken, loewdin) = charges_of(o, sys);
    let positions: Vec<[f64; 3]> = (0..sys.n_atoms())
        .map(|a| sys.position(AtomId::new(a)).value())
        .collect();
    let calc = graph.map(GraphCalculator::new);
    let (occupied, empty) = orbital_ladder(o);
    let homo = occupied.first().copied();
    let lumo = empty.first().copied();
    let koopmans = match (homo, lumo) {
        (Some(h), Some(l)) => Ok(mopt_descriptors::reactivity::global(-h, -l)),
        _ => Err("the orbitals have no HOMO or no LUMO".to_string()),
    };
    for d in options.molecular.iter().filter(|d| charge_based(d)) {
        let charges = |which: &str| -> Result<Vec<f64>, String> {
            if which == "mulliken" {
                mulliken
                    .clone()
                    .map_err(|e| format!("Mulliken charges: {e}"))
            } else {
                loewdin.clone().map_err(|e| format!("Loewdin charges: {e}"))
            }
        };
        let v: Result<Vec<f64>, String> = match d.class {
            Class::ElectronicAutocorrelation | Class::ElectronicBcut => {
                let which = if d.name.ends_with("_mulliken") {
                    "mulliken"
                } else {
                    "loewdin"
                };
                match (&calc, charges(which)) {
                    (Some(Ok(c)), Ok(q)) => {
                        let values = if which == "mulliken" {
                            AtomicValues {
                                mulliken: Some(q.as_slice()),
                                ..AtomicValues::default()
                            }
                        } else {
                            AtomicValues {
                                loewdin: Some(q.as_slice()),
                                ..AtomicValues::default()
                            }
                        };
                        c.evaluate(d, &values).map_err(|e| e.to_string())
                    }
                    (Some(Err(e)), _) => Err(e.to_string()),
                    (None, _) => Err("no bond graph".to_string()),
                    (_, Err(e)) => Err(e),
                }
            }
            Class::ElectronicMorse => charges("loewdin").and_then(|q| {
                mopt_descriptors::radial::morse(&positions, &q).map_err(|e| e.to_string())
            }),
            Class::ChargeStatistics => {
                let which = if d.name.ends_with("_mulliken") {
                    "mulliken"
                } else {
                    "loewdin"
                };
                charges(which).and_then(|q| {
                    mopt_descriptors::cpsa::charge_statistics(&q)
                        .map(|v| v.to_vec())
                        .map_err(|e| e.to_string())
                })
            }
            _ => {
                let nth = |list: &[f64], k: usize| {
                    list.get(k)
                        .map(|v| vec![*v])
                        .ok_or_else(|| format!("fewer than {} orbitals on that side", k + 1))
                };
                match d.name {
                    "homo_minus_1" => nth(&occupied, 1),
                    "homo_minus_2" => nth(&occupied, 2),
                    "lumo_plus_1" => nth(&empty, 1),
                    "lumo_plus_2" => nth(&empty, 2),
                    name => koopmans.as_ref().map_err(Clone::clone).map(|g| {
                        vec![match name {
                            "koopmans_ip" => g.ip,
                            "koopmans_ea" => g.ea,
                            "koopmans_hardness" => g.hardness,
                            "koopmans_chemical_potential" => g.chemical_potential,
                            _ => g.electrophilicity,
                        }]
                    }),
                }
            }
        };
        let method = match d.class {
            Class::Reactivity => "orbitals",
            _ => "charges",
        };
        push_rows(out, d, String::new(), v, method);
    }
}

/// The molecular electronic descriptors of the ions and the solvent-accessible areas (not
/// differentiated; module text) from the descriptors `desc` of `sys`.
fn ion_rows(
    sys: &MolecularSystem,
    desc: &Descriptors,
    graph: Option<&MolGraph>,
    options: &ExtendedOptions,
    out: &mut Extended,
) {
    let selected: Vec<&&'static Descriptor> = options
        .molecular
        .iter()
        .filter(|d| !charge_based(d))
        .collect();
    if selected.is_empty() {
        return;
    }
    let fukui = desc
        .fukui
        .as_ref()
        .map_err(|e| format!("Fukui functions: {e}"));
    let plus: Result<Vec<f64>, String> = fukui.clone().map(|f| f.iter().map(|x| x.plus).collect());
    let minus: Result<Vec<f64>, String> =
        fukui.clone().map(|f| f.iter().map(|x| x.minus).collect());
    let global = desc
        .global
        .as_ref()
        .map(|g| mopt_descriptors::reactivity::global(g.ionization_potential, g.electron_affinity))
        .map_err(|e| format!("the ions: {e}"));
    let calc = graph.map(GraphCalculator::new);
    let areas = || -> Result<Vec<f64>, String> {
        let a = Units::BOHR_TO_ANGSTROM;
        let positions: Vec<[f64; 3]> = (0..sys.n_atoms())
            .map(|k| sys.position(AtomId::new(k)).value().map(|c| c * a))
            .collect();
        // The points of the surface lie in the frame of the principal axes of the atoms (2.4.1),
        // so that the areas do not change when the molecule is turned (in the laboratory frame
        // the counted points changed them by up to some per cent). Axes of equal moments (a
        // symmetric or spherical top) leave a turn about them free.
        let positions = principal_frame(&positions);
        let radii: Vec<f64> = sys
            .elements
            .iter()
            .map(|e| vdw_radius_bohr(*e) * a)
            .collect();
        mopt_descriptors::shape::surface_and_volume(
            &positions,
            &radii,
            CPSA_PROBE_ANGSTROM,
            CPSA_POINTS,
        )
        .map(|(_, _, per_atom)| per_atom)
        .map_err(|e| e.to_string())
    };
    let mut cpsa: Option<Result<[f64; 25], String>> = None;
    for d in selected {
        match d.class {
            Class::ElectronicAutocorrelation | Class::ElectronicBcut => {
                let f = if d.name.ends_with("_plus") {
                    &plus
                } else {
                    &minus
                };
                let v = match (&calc, f) {
                    (Some(Ok(c)), Ok(f)) => {
                        let values = AtomicValues {
                            fukui_plus: Some(f.as_slice()),
                            fukui_minus: Some(f.as_slice()),
                            ..AtomicValues::default()
                        };
                        c.evaluate(d, &values).map_err(|e| e.to_string())
                    }
                    (Some(Err(e)), _) => Err(e.to_string()),
                    (None, _) => Err("no bond graph".to_string()),
                    (_, Err(e)) => Err(e.clone()),
                };
                push_rows(out, d, String::new(), v, "ions");
            }
            Class::Cpsa => {
                let all = cpsa
                    .get_or_insert_with(|| {
                        let q = desc
                            .lowdin
                            .as_ref()
                            .map_err(|e| format!("Loewdin charges: {e}"))?;
                        let sa = areas()?;
                        mopt_descriptors::cpsa::cpsa(q, &sa).map_err(|e| e.to_string())
                    })
                    .clone();
                let k = mopt_descriptors::cpsa::CPSA_NAMES
                    .iter()
                    .position(|n| *n == d.name)
                    .unwrap_or(0);
                push_rows(
                    out,
                    d,
                    String::new(),
                    all.map(|v| vec![v[k]]),
                    "charges, areas",
                );
            }
            _ => match d.args.len() {
                // Local descriptors: one row per atom.
                1 => {
                    let f = if d.name.ends_with("_plus") {
                        &plus
                    } else {
                        &minus
                    };
                    match (&global, f) {
                        (Ok(g), Ok(f)) => {
                            let (s, w) = mopt_descriptors::reactivity::local(g, f);
                            let values = if d.name.starts_with("local_softness") {
                                s
                            } else {
                                w
                            };
                            for (k, v) in values.iter().enumerate() {
                                push_rows(out, d, (k + 1).to_string(), Ok(vec![*v]), "ions");
                            }
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            push_rows(out, d, String::new(), Err(e.clone()), "ions")
                        }
                    }
                }
                _ => {
                    let v = global.as_ref().map_err(Clone::clone).map(|g| {
                        vec![match d.name {
                            "softness" => g.softness,
                            "max_charge_transfer" => g.max_charge_transfer,
                            "electron_donating_power" => g.donating,
                            "electron_accepting_power" => g.accepting,
                            "electrofugality" => g.electrofugality,
                            _ => g.nucleofugality,
                        }]
                    });
                    push_rows(out, d, String::new(), v, "ions");
                }
            },
        }
    }
}

/// The rings of the options or of the bond graph.
fn rings_of(sys: &MolecularSystem, options: &ExtendedOptions) -> MoptResult<Vec<Vec<usize>>> {
    match &options.rings {
        Some(r) => Ok(r.clone()),
        None => Ok(bond_graph(sys)?.rings),
    }
}

/// The geometric and steric descriptors of `sys` (module documentation).
pub fn geometric(sys: &MolecularSystem, options: &ExtendedOptions) -> MoptResult<Extended> {
    let mut out = Extended {
        params: options.params.clone(),
        ..Extended::default()
    };
    let mut tasks = Vec::new();
    if !options.geometric.is_empty() {
        let mut graph = bond_graph(sys)?;
        if let Some(r) = &options.rings {
            graph.rings = r.clone();
        }
        tasks = auto_tasks(sys, &graph, &options.geometric, &options.sterimol);
        let idle: Vec<&str> = options
            .geometric
            .iter()
            .filter(|d| tasks.is_empty() || options.named.contains(d))
            .filter(|d| {
                !tasks
                    .iter()
                    .chain(&options.explicit)
                    .any(|t| t.descriptor.name == d.name)
            })
            .map(|d| d.name)
            .collect();
        if !idle.is_empty() {
            out.missing.push(format!(
                "{}: this structure has nothing they are chosen for on their own (rings, \
                 stacked rings, metals, donors, ...; -desc_on gives a descriptor its atoms)",
                idle.join(", ")
            ));
        }
    }
    tasks.extend(options.explicit.iter().cloned());
    if !options.graph.is_empty() {
        graph_rows(sys, &options.graph, &mut out);
    }
    for task in &tasks {
        let v = evaluate_task(sys, task, &options.params, options.gradients);
        let d = task.descriptor;
        let atoms = task.atoms_label();
        match v.values {
            Ok(values) => {
                for (k, value) in values.iter().enumerate() {
                    out.rows.push(Row {
                        name: d.name.to_string(),
                        atoms: atoms.clone(),
                        component: d.components[k].to_string(),
                        value: *value,
                        unit: d.unit,
                        method: "AD".to_string(),
                    });
                }
                if let Some(g) = v.gradients {
                    for (k, grad) in g.into_iter().enumerate() {
                        out.gradients.push(GradientRow {
                            of: (
                                d.name.to_string(),
                                atoms.clone(),
                                d.components[k].to_string(),
                            ),
                            atoms: grad,
                            method: "AD".to_string(),
                        });
                    }
                }
            }
            Err(why) => out.missing.push(format!("{} ({atoms}): {why}", d.name)),
        }
    }
    Ok(out)
}

/// The shells of the Gaussian basis of `o` at the positions of `sys`.
fn shells_of(o: &Orbitals, sys: &MolecularSystem) -> Option<Vec<Shell>> {
    let basis = o.basis.as_ref()?;
    basis
        .shells
        .iter()
        .map(|s| {
            (s.atom < sys.n_atoms()).then(|| Shell {
                center: sys.position(AtomId::new(s.atom)).value(),
                l: s.l,
                exponents: s.exponents.clone(),
                coefficients: s.coefficients.clone(),
                cartesian: s.cartesian,
            })
        })
        .collect()
}

/// The integrals of `op` over the basis of `o`, if it has one that reproduces its overlap.
fn basis_integrals(
    o: &Orbitals,
    sys: &MolecularSystem,
    op: &Operator,
) -> Result<Vec<mopt_descriptors::matrix::Matrix>, String> {
    let shells = shells_of(o, sys).ok_or_else(|| {
        "the calculator does not hand out the Gaussian basis of its orbitals".to_string()
    })?;
    let s = integrals(&shells, &Operator::Overlap).map_err(|e| e.to_string())?;
    let given = to_matrix(&o.overlap);
    let s = s.first().ok_or("no overlap")?;
    if s.rows != given.rows {
        return Err(format!(
            "the basis has {} functions, the orbitals {}",
            s.rows, given.rows
        ));
    }
    let worst = s
        .data
        .iter()
        .zip(&given.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    if worst > 1e-6 {
        return Err(format!(
            "the integrals over the basis do not reproduce the overlap of the calculator \
             (max difference {worst:.2e})"
        ));
    }
    integrals(&shells, op).map_err(|e| e.to_string())
}

/// The dipole moment (e Bohr) about `origin` (Bohr) of the density of `o` and the cores of `sys`;
/// the reason where the orbitals have no Gaussian basis that reproduces their overlap.
pub fn dipole_moment(
    o: &Orbitals,
    sys: &MolecularSystem,
    origin: [f64; 3],
) -> Result<[f64; 3], String> {
    let positions: Vec<[f64; 3]> = (0..sys.n_atoms())
        .map(|a| sys.position(AtomId::new(a)).value())
        .collect();
    let cores = reference_electrons(o, sys)?;
    let d = basis_integrals(o, sys, &Operator::Dipole(origin))?;
    let [x, y, z] = d.as_slice() else {
        return Err("three dipole integrals expected".to_string());
    };
    let d = [x.clone(), y.clone(), z.clone()];
    formulas::dipole(&total_density(o), &d, &cores, &positions, origin).map_err(|e| e.to_string())
}

/// The further electronic descriptors of `sys` from its orbitals `o` (module documentation).
pub fn electronic(
    sys: &MolecularSystem,
    o: &Orbitals,
    options: &ExtendedOptions,
    rings: &[Vec<usize>],
    graph: Option<&MolGraph>,
) -> Extended {
    let mut out = Extended::default();
    if options.wants_charge_based() {
        charge_rows(sys, o, graph, options, &mut out);
    }
    let row = |name: &str, atoms: String, component: &str, value: f64, method: &str| {
        let unit = mopt_descriptors::find(name).map_or(Unit::Number, |d| d.unit);
        Row {
            name: name.to_string(),
            atoms,
            component: component.to_string(),
            value,
            unit,
            method: method.to_string(),
        }
    };
    let label = |r: &[usize]| {
        r.iter()
            .map(|a| (a + 1).to_string())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let z: Vec<u8> = sys.elements.iter().map(|e| e.atomic_number()).collect();
    if (options.wants("mulliken_spin") || options.wants("loewdin_spin")) && o.beta.is_some() {
        match spin_populations(o) {
            Ok((m, l)) => {
                for (k, (a, b)) in m.iter().zip(&l).enumerate() {
                    if options.wants("mulliken_spin") {
                        out.rows
                            .push(row("mulliken_spin", (k + 1).to_string(), "", *a, "density"));
                    }
                    if options.wants("loewdin_spin") {
                        out.rows
                            .push(row("loewdin_spin", (k + 1).to_string(), "", *b, "density"));
                    }
                }
            }
            Err(e) => out.missing.push(format!("spin populations: {e}")),
        }
    }
    let ring_names = ["ring_index", "mci", "pdi", "flu", "av1245", "avmin"];
    let need_di =
        options.wants("delocalization_index") || ring_names.iter().any(|n| options.wants(n));
    if need_di {
        let di = delocalization_matrix(o);
        let orth = orthogonal_spin_densities(o);
        match (di, orth, atoms_of(o)) {
            (Ok(di), Ok(orth), Ok((atoms, count))) => {
                if options.wants("delocalization_index") {
                    for a in 0..count {
                        for b in a + 1..count {
                            if di.get(a, b) >= DELOCALIZATION_THRESHOLD {
                                out.rows.push(row(
                                    "delocalization_index",
                                    format!("{} {}", a + 1, b + 1),
                                    "",
                                    di.get(a, b),
                                    "density",
                                ));
                            }
                        }
                    }
                }
                for r in rings {
                    let lab = label(r);
                    if options.wants("ring_index") {
                        match formulas::ring_index(&orth, atoms, count, r) {
                            Ok(v) => {
                                out.rows
                                    .push(row("ring_index", lab.clone(), "", v, "density"))
                            }
                            Err(e) => out.missing.push(format!("ring_index ({lab}): {e}")),
                        }
                    }
                    if options.wants("mci") {
                        match formulas::mci(&orth, atoms, count, r) {
                            Ok(v) => out.rows.push(row("mci", lab.clone(), "", v, "density")),
                            Err(e) => out.missing.push(format!("mci ({lab}): {e}")),
                        }
                    }
                    if (options.wants("av1245") || options.wants("avmin")) && r.len() >= 6 {
                        match formulas::av1245(&orth, atoms, count, r) {
                            Ok((av, min)) => {
                                if options.wants("av1245") {
                                    out.rows.push(row("av1245", lab.clone(), "", av, "density"));
                                }
                                if options.wants("avmin") {
                                    out.rows.push(row("avmin", lab.clone(), "", min, "density"));
                                }
                            }
                            Err(e) => out.missing.push(format!("av1245 ({lab}): {e}")),
                        }
                    }
                    if options.wants("pdi") && r.len() == 6 {
                        if let Ok(v) = formulas::pdi(&di, r) {
                            out.rows.push(row("pdi", lab.clone(), "", v, "density"));
                        }
                    }
                    if options.wants("flu") {
                        let refs: Option<Vec<f64>> = (0..r.len())
                            .map(|k| {
                                let (a, b) = (z[r[k]], z[r[(k + 1) % r.len()]]);
                                let key = (a.min(b), a.max(b));
                                options
                                    .flu_references
                                    .iter()
                                    .find(|(p, _)| *p == key)
                                    .map(|(_, v)| *v)
                            })
                            .collect();
                        match refs {
                            Some(refs) => match formulas::flu(&di, r, &refs) {
                                Ok(v) => out.rows.push(row("flu", lab.clone(), "", v, "density")),
                                Err(e) => out.missing.push(format!("flu ({lab}): {e}")),
                            },
                            None => out.missing.push(format!(
                                "flu ({lab}): needs the reference delocalization index of every \
                                 bond type of the ring of the same method (-flu_ref C-C=...)"
                            )),
                        }
                    }
                }
            }
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                out.missing
                    .push(format!("delocalization and ring indices: {e}"));
            }
        }
    }
    let moments = options.wants("dipole") || options.wants("quadrupole");
    if moments || options.wants("esp_nucleus") {
        let positions: Vec<[f64; 3]> = (0..sys.n_atoms())
            .map(|a| sys.position(AtomId::new(a)).value())
            .collect();
        match reference_electrons(o, sys) {
            Err(why) => out.missing.push(format!("moments and potentials: {why}")),
            Ok(cores) => {
                let origin = formulas::charge_centre(&cores, &positions);
                let p = total_density(o);
                if moments {
                    let exact = basis_integrals(o, sys, &Operator::Dipole(origin)).and_then(|d| {
                        let q = basis_integrals(o, sys, &Operator::SecondMoments(origin))?;
                        let d: [_; 3] = std::array::from_fn(|k| d[k].clone());
                        let q: [_; 6] = std::array::from_fn(|k| q[k].clone());
                        let mu = formulas::dipole(&p, &d, &cores, &positions, origin)
                            .map_err(|e| e.to_string())?;
                        let th = formulas::quadrupole(&p, &q, &cores, &positions, origin)
                            .map_err(|e| e.to_string())?;
                        Ok((mu, th))
                    });
                    let (mu, th, method) = match exact {
                        Ok((mu, th)) => (mu, th, "density".to_string()),
                        Err(why) => match lowdin_populations(o) {
                            Ok(n) => {
                                let q: Vec<f64> =
                                    cores.iter().zip(&n).map(|(c, e)| c - e).collect();
                                let mu = formulas::point_charge_dipole(&q, &positions, origin);
                                let th = formulas::traceless(
                                    formulas::point_charge_second_moments(&q, &positions, origin),
                                );
                                out.missing.push(format!(
                                    "moments from the density: {why}; given from the Loewdin \
                                     charges as point charges"
                                ));
                                (mu, th, "Loewdin point charges".to_string())
                            }
                            Err(e) => {
                                out.missing.push(format!("moments: {why}; {e}"));
                                ([f64::NAN; 3], [f64::NAN; 6], String::new())
                            }
                        },
                    };
                    if mu[0].is_finite() {
                        if options.wants("dipole") {
                            let total = (mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]).sqrt();
                            for (c, v) in ["x", "y", "z", "total"]
                                .iter()
                                .zip(mu.iter().chain([&total]))
                            {
                                out.rows.push(row("dipole", String::new(), c, *v, &method));
                            }
                        }
                        if options.wants("quadrupole") {
                            for (c, v) in ["xx", "yy", "zz", "xy", "xz", "yz"].iter().zip(&th) {
                                out.rows
                                    .push(row("quadrupole", String::new(), c, *v, &method));
                            }
                        }
                    }
                }
                if options.wants("esp_nucleus") {
                    match basis_integrals(o, sys, &Operator::Potential(positions.clone())).and_then(
                        |v| {
                            formulas::potential_at_nuclei(&p, &v, &cores, &positions)
                                .map_err(|e| e.to_string())
                        },
                    ) {
                        Ok(v) => {
                            for (k, x) in v.iter().enumerate() {
                                out.rows.push(row(
                                    "esp_nucleus",
                                    (k + 1).to_string(),
                                    "",
                                    *x,
                                    "density",
                                ));
                            }
                        }
                        Err(why) => out.missing.push(format!("potential at the nuclei: {why}")),
                    }
                }
            }
        }
    }
    out
}

/// The orbitals of `sys` with the calculator `name` (`options`) of `registry`.
fn orbitals_at(
    registry: &CalculatorRegistry,
    name: &str,
    options: &CalculatorOptions,
    sys: &MolecularSystem,
) -> MoptResult<Orbitals> {
    let calc = registry.create(name, options, sys)?;
    calc.evaluate(sys, &EvalRequest::ENERGY_ONLY)?;
    calc.orbitals(sys)?.ok_or_else(|| {
        MoptError::unsupported(format!(
            "the calculator '{}' does not hand out its orbitals",
            calc.name()
        ))
    })
}

/// Everything of `run_descriptors -desc ...` for `sys`: the geometric and steric descriptors,
/// those of the bond graph, and with the descriptors `desc` of the three systems (the
/// orbitals of `N` when the calculator gave them) the electronic ones, with their gradients
/// where asked (central differences with the calculator `name`).
pub fn extended(
    registry: &CalculatorRegistry,
    name: &str,
    calc_options: &CalculatorOptions,
    sys: &MolecularSystem,
    desc: &Descriptors,
    options: &ExtendedOptions,
) -> MoptResult<Extended> {
    extended_with(Some((registry, name, calc_options)), sys, desc, options)
}

/// [`extended`] for the descriptors `desc` of files
/// ([`crate::workflow::descriptors::descriptors_from_files`]): the same, but no gradients of
/// the electronic descriptors (there are no orbitals of displaced structures; the reason is
/// noted).
pub fn extended_from_files(
    sys: &MolecularSystem,
    desc: &Descriptors,
    options: &ExtendedOptions,
) -> MoptResult<Extended> {
    extended_with(None, sys, desc, options)
}

/// The calculator of the central differences: its registry, name and options.
type FdCalculator<'a> = (&'a CalculatorRegistry, &'a str, &'a CalculatorOptions);

fn extended_with(
    calculator: Option<FdCalculator<'_>>,
    sys: &MolecularSystem,
    desc: &Descriptors,
    options: &ExtendedOptions,
) -> MoptResult<Extended> {
    let mut out = geometric(sys, options)?;
    if options.electronic.is_empty() && options.molecular.is_empty() {
        return Ok(out);
    }
    let orbitals = desc.systems[1].orbitals.as_ref();
    let graph = if options.molecular.iter().any(|d| {
        matches!(
            d.class,
            Class::ElectronicAutocorrelation | Class::ElectronicBcut
        )
    }) {
        match molecular_graph(sys) {
            Ok((_, g)) => Some(g),
            Err(e) => {
                out.missing
                    .push(format!("the electronic descriptors of the bond graph: {e}"));
                None
            }
        }
    } else {
        None
    };
    ion_rows(sys, desc, graph.as_ref(), options, &mut out);
    if options.electronic.is_empty() && !options.wants_charge_based() {
        return Ok(out);
    }
    let rings = rings_of(sys, options)?;
    match orbitals {
        Err(why) => out
            .missing
            .push(format!("the electronic descriptors of -desc: {why}")),
        Ok(o) => {
            let e = electronic(sys, o, options, &rings, graph.as_ref());
            if options.gradients && !e.rows.is_empty() {
                match calculator {
                    Some((registry, name, calc_options)) => {
                        out.gradients.extend(electronic_gradients(
                            registry,
                            name,
                            calc_options,
                            sys,
                            options,
                            &rings,
                            graph.as_ref(),
                            &e,
                        ));
                    }
                    None => out.missing.push(
                        "gradients of the electronic descriptors: the orbitals come from \
                         files, and there are none of displaced structures (a program run \
                         through ASE with -calc_opt orbital_reader=... gives them)"
                            .to_string(),
                    ),
                }
            }
            out.rows.extend(e.rows);
            out.missing.extend(e.missing);
        }
    }
    Ok(out)
}

/// The gradients of the electronic rows `e` by central differences of whole calculations.
#[allow(clippy::too_many_arguments)]
fn electronic_gradients(
    registry: &CalculatorRegistry,
    name: &str,
    calc_options: &CalculatorOptions,
    sys: &MolecularSystem,
    options: &ExtendedOptions,
    rings: &[Vec<usize>],
    graph: Option<&MolGraph>,
    e: &Extended,
) -> Vec<GradientRow> {
    let x = sys.coords_flat_bohr();
    let n = x.nrows();
    let mut table: BTreeMap<String, Vec<f64>> = e
        .rows
        .iter()
        .map(|r| (r.key(), vec![f64::NAN; n]))
        .collect();
    for i in 0..n {
        let at = |d: f64| -> Option<BTreeMap<String, f64>> {
            let mut y = x.clone();
            y[i] += d;
            let s = sys.with_flat_coords_bohr(&y).ok()?;
            let o = orbitals_at(registry, name, calc_options, &s).ok()?;
            Some(
                electronic(&s, &o, options, rings, graph)
                    .rows
                    .iter()
                    .map(|r| (r.key(), r.value))
                    .collect(),
            )
        };
        if let (Some(up), Some(down)) = (at(FD_STEP_BOHR), at(-FD_STEP_BOHR)) {
            for (k, g) in table.iter_mut() {
                if let (Some(a), Some(b)) = (up.get(k), down.get(k)) {
                    g[i] = (a - b) / (2.0 * FD_STEP_BOHR);
                }
            }
        }
    }
    e.rows
        .iter()
        .filter_map(|r| {
            let g = table.get(&r.key())?;
            Some(GradientRow {
                of: (r.name.clone(), r.atoms.clone(), r.component.clone()),
                atoms: (0..n / 3)
                    .map(|a| (a, [g[3 * a], g[3 * a + 1], g[3 * a + 2]]))
                    .collect(),
                method: "finite differences".to_string(),
            })
        })
        .collect()
}

/// Write the files of `e` into `dir` and its lines to `log` (module documentation).
pub fn write_extended(e: &Extended, dir: &Path, log: &Logger) -> MoptResult<()> {
    let mut csv = String::from("name,atoms,component,value,unit,value_au,unit_au,method\n");
    let mut rows_json = Vec::new();
    log.info("Descriptors of -desc (run_descriptors -desc list names them)");
    for r in &e.rows {
        let (unit, factor) = r.unit.shown();
        let _ = writeln!(
            csv,
            "{},{},{},{:.10},{},{:.12},{},{}",
            r.name,
            r.atoms,
            r.component,
            r.value * factor,
            unit,
            r.value,
            r.unit.atomic(),
            r.method
        );
        log.info(&format!(
            "  {:<24} {:<20} {:<6} {:>16.8} {}{}",
            r.name,
            r.atoms,
            r.component,
            r.value * factor,
            unit,
            if r.method == "AD" {
                String::new()
            } else {
                format!(" ({})", r.method)
            }
        ));
        let mut m = BTreeMap::new();
        m.insert("name".to_string(), JsonValue::String(r.name.clone()));
        m.insert("atoms".to_string(), JsonValue::String(r.atoms.clone()));
        m.insert(
            "component".to_string(),
            JsonValue::String(r.component.clone()),
        );
        m.insert("value".to_string(), JsonValue::Number(r.value * factor));
        m.insert("unit".to_string(), JsonValue::String(unit.to_string()));
        m.insert("value_au".to_string(), JsonValue::Number(r.value));
        m.insert(
            "unit_au".to_string(),
            JsonValue::String(r.unit.atomic().to_string()),
        );
        m.insert("method".to_string(), JsonValue::String(r.method.clone()));
        rows_json.push(JsonValue::Object(m));
    }
    std::fs::write(dir.join("descriptors_extended.csv"), csv)?;
    let mut doc = BTreeMap::new();
    doc.insert("values".to_string(), JsonValue::Array(rows_json));
    doc.insert(
        "not_computed".to_string(),
        JsonValue::Array(
            e.missing
                .iter()
                .map(|m| JsonValue::String(m.clone()))
                .collect(),
        ),
    );
    let mut params = BTreeMap::new();
    for (k, v) in &e.params {
        params.insert(k.clone(), JsonValue::Number(*v));
    }
    doc.insert("parameters".to_string(), JsonValue::Object(params));
    std::fs::write(
        dir.join("descriptors_extended.json"),
        JsonValue::Object(doc).to_string_pretty() + "\n",
    )?;
    if !e.gradients.is_empty() {
        let mut g = String::from("name,atoms,component,atom,dx,dy,dz,method\n");
        for row in &e.gradients {
            for (a, d) in &row.atoms {
                let _ = writeln!(
                    g,
                    "{},{},{},{},{:.10e},{:.10e},{:.10e},{}",
                    row.of.0,
                    row.of.1,
                    row.of.2,
                    a + 1,
                    d[0],
                    d[1],
                    d[2],
                    row.method
                );
            }
        }
        std::fs::write(dir.join("descriptors_gradients.csv"), g)?;
    }
    for why in &e.missing {
        log.info(&format!("  not computed: {why}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::principal_frame;

    /// A turned and moved structure has the same coordinates in the frame of its principal axes,
    /// so that the areas of the charged partial surfaces do not depend on its orientation.
    #[test]
    fn the_principal_frame_is_the_same_for_a_turned_structure() {
        let atoms = [
            [-1.168, -0.400, 0.000],
            [0.214, 0.230, 0.000],
            [1.204, -0.795, 0.000],
            [-1.938, 0.375, 0.000],
            [-1.300, -1.032, 0.882],
            [-1.250, -1.000, -0.900],
            [0.346, 0.865, 0.880],
            [0.360, 0.850, -0.860],
            [2.069, -0.373, 0.100],
        ];
        let (a, b, c) = (0.7_f64, -1.9_f64, 2.4_f64);
        let r = [
            [b.cos() * c.cos(), -b.cos() * c.sin(), b.sin()],
            [
                a.sin() * b.sin() * c.cos() + a.cos() * c.sin(),
                -a.sin() * b.sin() * c.sin() + a.cos() * c.cos(),
                -a.sin() * b.cos(),
            ],
            [
                -a.cos() * b.sin() * c.cos() + a.sin() * c.sin(),
                a.cos() * b.sin() * c.sin() + a.sin() * c.cos(),
                a.cos() * b.cos(),
            ],
        ];
        let turned: Vec<[f64; 3]> = atoms
            .iter()
            .map(|p| {
                [0, 1, 2]
                    .map(|i| r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2] + [3.0, -1.0, 0.5][i])
            })
            .collect();
        let (x, y) = (principal_frame(&atoms), principal_frame(&turned));
        for (p, q) in x.iter().zip(&y) {
            for k in 0..3 {
                assert!((p[k] - q[k]).abs() < 1e-9, "{p:?} {q:?}");
            }
        }
    }
}
