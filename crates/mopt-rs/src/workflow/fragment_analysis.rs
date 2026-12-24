//! The energy of a structure, or of every structure of a path, as the distortion of its
//! fragments and the interaction between them (`edamain`, `-eda` of `optmain` and `ircmain`;
//! `docs/source/energy_decomposition.md`):
//!
//! ```text
//! dE(x) = E(x) - sum_i E_i(relaxed) = dE_strain(x) + dE_int(x)
//! dE_strain(x) = sum_i [ E_i(at its geometry in x) - E_i(relaxed) ]
//! dE_int(x)    = E(x) - sum_i E_i(at its geometry in x)
//! ```
//!
//! (the distortion/interaction or activation strain model: S. Nagase, K. Morokuma, J. Am. Chem.
//! Soc. 1978, 100, 1666, doi:10.1021/ja00474a005; F. M. Bickelhaupt, J. Comput. Chem. 1999, 20,
//! 114; D. H. Ess, K. N. Houk, J. Am. Chem. Soc. 2007, 129, 10646, doi:10.1021/ja0734086; F. M.
//! Bickelhaupt, K. N. Houk, Angew. Chem. Int. Ed. 2017, 56, 10070, doi:10.1002/anie.201701486).
//! It needs energies only and so works with every calculator. A calculator that divides its
//! energy ([`Calculator::interaction_terms`]) adds the parts of `dE_int`.
//!
//! No basis set superposition error is corrected: a fragment is computed in its own basis.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::analysis::path_map::mass_weighted_distance;
use crate::domain::{AtomId, EvalRequest, MolecularSystem, Units};
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::opt::state_machine::OptimizerSettings;
use crate::pes::calculator::Calculator;
use crate::pes::combine::{PesExpr, TaskSpec};
use crate::pes::fragments::{check_fragments, Fragment, InteractionTerms};
use crate::workflow::driver::CalculatorSet;
use crate::workflow::electron_transfer::optimize;
use crate::workflow::Observer;

/// What the distortion of the fragments is counted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StrainReference {
    /// Every fragment optimized alone (the default).
    #[default]
    Relaxed,
    /// The fragments as they are in the first structure.
    First,
    /// The interaction only.
    None,
}

impl StrainReference {
    /// `relaxed`, `first` or `none`.
    pub fn parse(text: &str) -> MoptResult<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "relaxed" => Ok(Self::Relaxed),
            "first" => Ok(Self::First),
            "none" => Ok(Self::None),
            other => Err(MoptError::parse(format!(
                "-eda_reference {other}: relaxed (every fragment optimized alone, the default), \
                 first (the fragments of the first structure) or none (no distortion)"
            ))),
        }
    }

    /// Its name in the settings.
    pub fn name(self) -> &'static str {
        match self {
            Self::Relaxed => "relaxed",
            Self::First => "first",
            Self::None => "none",
        }
    }
}

/// The settings of an analysis.
#[derive(Debug, Clone)]
pub struct AnalysisSettings {
    /// The fragments.
    pub fragments: Vec<Fragment>,
    /// The reference of the distortion.
    pub reference: StrainReference,
    /// Distances that are listed with every structure.
    pub distances: Vec<[AtomId; 2]>,
    /// The optimizations of the fragments.
    pub optimizer: OptimizerSettings,
}

/// A fragment the distortion is counted from.
#[derive(Debug, Clone)]
pub struct ReferenceFragment {
    /// Its structure.
    pub system: MolecularSystem,
    /// Its energy (Hartree).
    pub energy: f64,
    /// Whether its optimization converged (`true` where none was made).
    pub converged: bool,
}

/// The analysis of one structure (Hartree).
#[derive(Debug, Clone)]
pub struct AnalyzedStructure {
    /// The arc length from the first structure (amu^(1/2) Bohr).
    pub arc_length: f64,
    /// Its energy.
    pub energy: f64,
    /// The energies of the fragments at their geometry in it.
    pub fragments: Vec<f64>,
    /// The distortion of every fragment; empty without a reference.
    pub strain: Vec<f64>,
    /// The distances asked for (Bohr).
    pub distances: Vec<f64>,
    /// The parts of the interaction, where the calculator gives them.
    pub terms: Option<InteractionTerms>,
}

impl AnalyzedStructure {
    /// `E - sum E(fragment)`.
    pub fn interaction(&self) -> f64 {
        self.energy - self.fragments.iter().sum::<f64>()
    }

    /// The distortion of all fragments, with a reference.
    pub fn total_strain(&self) -> Option<f64> {
        (!self.strain.is_empty()).then(|| self.strain.iter().sum())
    }

    /// Distortion and interaction: the energy above the reference.
    pub fn relative_energy(&self) -> Option<f64> {
        Some(self.total_strain()? + self.interaction())
    }
}

/// The analysis of a path.
#[derive(Debug, Clone)]
pub struct FragmentAnalysis {
    /// The structures.
    pub structures: Vec<AnalyzedStructure>,
    /// What the distortion is counted from; empty without.
    pub references: Vec<ReferenceFragment>,
}

fn energy(calc: &dyn Calculator, sys: &MolecularSystem) -> MoptResult<f64> {
    Ok(calc
        .evaluate(sys, &EvalRequest::ENERGY_ONLY)?
        .energy
        .value())
}

/// Analyse `structures` (the structures of a path in their order, or one) with the calculator
/// `whole` of the structure and `parts` of the fragments. `observers` see the optimizations of the
/// fragments; `progress` is told every structure.
pub fn analyze(
    structures: &[MolecularSystem],
    settings: &AnalysisSettings,
    whole: &dyn Calculator,
    parts: &[&dyn Calculator],
    observers: &mut [&mut dyn Observer],
    progress: &mut dyn FnMut(usize, &AnalyzedStructure),
) -> MoptResult<FragmentAnalysis> {
    let first = structures
        .first()
        .ok_or_else(|| MoptError::config("an energy decomposition without a structure"))?;
    if parts.len() != settings.fragments.len() {
        return Err(MoptError::config(format!(
            "{} calculators for {} fragments",
            parts.len(),
            settings.fragments.len()
        )));
    }
    let mut out: Vec<AnalyzedStructure> = Vec::with_capacity(structures.len());
    let mut arc_length = 0.0;
    for (k, sys) in structures.iter().enumerate() {
        let what = || format!("structure {}", k + 1);
        if sys.elements != first.elements {
            return Err(MoptError::config(format!(
                "structure {} has other atoms than the first",
                k + 1
            )));
        }
        check_fragments(sys, &settings.fragments).context(what())?;
        if k > 0 {
            arc_length +=
                mass_weighted_distance(sys, &structures[k - 1])? * Units::ANGSTROM_TO_BOHR;
        }
        let terms = whole
            .interaction_terms(sys, &settings.fragments)
            .context(what())?;
        let (total, fragments) = match &terms {
            Some(t) => (t.energy, t.fragments.clone()),
            None => {
                let mut each = Vec::with_capacity(parts.len());
                for (i, (f, calc)) in settings.fragments.iter().zip(parts).enumerate() {
                    each.push(energy(*calc, &f.of(sys)?).context(format!(
                        "fragment {} of structure {}",
                        i + 1,
                        k + 1
                    ))?);
                }
                (energy(whole, sys).context(what())?, each)
            }
        };
        let mut distances = Vec::with_capacity(settings.distances.len());
        for [a, b] in &settings.distances {
            let (a, b) = (a.check(sys.n_atoms())?, b.check(sys.n_atoms())?);
            let x = sys.coords_bohr();
            distances.push(
                (0..3)
                    .map(|c| (x[(a.index(), c)] - x[(b.index(), c)]).powi(2))
                    .sum::<f64>()
                    .sqrt(),
            );
        }
        let point = AnalyzedStructure {
            arc_length,
            energy: total,
            fragments,
            strain: Vec::new(),
            distances,
            terms,
        };
        progress(k, &point);
        out.push(point);
    }
    let mut references = Vec::new();
    if settings.reference != StrainReference::None {
        for (i, (f, calc)) in settings.fragments.iter().zip(parts).enumerate() {
            // The optimization starts where the path distorts the fragment least.
            let best = match settings.reference {
                StrainReference::Relaxed => (0..out.len())
                    .min_by(|&a, &b| out[a].fragments[i].total_cmp(&out[b].fragments[i]))
                    .unwrap_or(0),
                _ => 0,
            };
            let start = f.of(&structures[best])?;
            let given = out[best].fragments[i];
            let reference = if settings.reference == StrainReference::Relaxed && f.atoms.len() > 1 {
                let calcs = CalculatorSet::single(*calc);
                let (system, converged) = optimize(
                    PesExpr::Task(TaskSpec::whole("fragment")),
                    &start,
                    &settings.optimizer,
                    &calcs,
                    observers,
                )
                .context(format!("the optimization of fragment {}", i + 1))?;
                ReferenceFragment {
                    energy: energy(*calc, &system)?,
                    system,
                    converged,
                }
            } else {
                ReferenceFragment {
                    system: start,
                    energy: given,
                    converged: true,
                }
            };
            for p in &mut out {
                p.strain.push(p.fragments[i] - reference.energy);
            }
            references.push(reference);
        }
    }
    Ok(FragmentAnalysis {
        structures: out,
        references,
    })
}
