//! The g-xTB calculator: reference selection, validation of charge and multiplicity, warm
//! starts, and the notes with the atomic magnetization of G.
//!
//! One evaluation: check the structure (no cell, elements 1 to 103, charge and multiplicity
//! possible for the electrons, the reference able to describe the multiplicity); build the
//! geometry layer; solve the SCF from the state of the nearest earlier structure with the same
//! atoms, charge, multiplicity and reference (G always, after its first structure; `guess=eeqbc`
//! starts R, U and RO from the EEQ-BC charges every time); then the gradient
//! ([`super::gradient::gradient`], with the SCF accuracy tightened to at least
//! [`GRADIENT_ACCURACY`]) and, on request, the analytic Hessian ([`super::hessian::hessian`], its
//! memory checked first, the SCF accuracy tightened to at least [`HESSIAN_ACCURACY`]; its
//! coupled-perturbed equations start from those of the last Hessian where that is near,
//! `RESPONSE_REACH`, not with `guess=eeqbc`). G writes
//! the atomic magnetization vectors of every converged SCF to the notes
//! ([`Calculator::take_notes`]), which reach the run log and the console. The third derivatives
//! along displacement patterns ([`Calculator::cubic_contractions`], [`super::cubic`]) solve their
//! own SCF, started like the one of an evaluation, and start their coupled-perturbed equations
//! like those of a Hessian.
//!
//! **Orbitals.** Every evaluation keeps the orbitals of its structure ([`GxtbElectronic`],
//! [`super::orbitals`]): [`Gxtb::electronic`] and [`Calculator::orbitals`] hand them out without
//! a second SCF where the structure (its hash) is the last one evaluated. The evaluation reports
//! the frontier orbital energies, the Mulliken charges of the SCF and, for U, RO and G, `<S^2>`
//! with the true overlap ([`crate::domain::Orbitals::spin_square`]; RO: `S (S + 1)`) whenever it
//! differs from the last one reported by more than [`SPIN_SQUARE_CHANGE`].
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use faer::{Col, Mat};
use rayon::prelude::*;

use super::cap_response::CapDerivative;
use super::caps::{CapParameter, Caps};
use super::density::{atomic_magnetization, magnetization_report};
use super::eeqbc::EeqbcSetup;
use super::functional::{Functional, TermEnergies};
use super::geometry::GeometryLayer;
use super::hessian::Derivatives;
use super::options::{GxtbOptions, Reference};
use super::params::GxtbParams;
use super::response::KeptResponse;
use super::scf::{self, ElectronCount, Guess, ScfState};
use super::stability::{self, ExternalMode, StabilityMode, StabilitySettings};
use crate::core_infra::batch::{Origin, PerJob};
use crate::domain::{
    structure_hash, Element, EvalOutput, EvalRequest, MolecularSystem, OrbitalData, Orbitals,
    Quantity, SpinCharge,
};
use crate::error::{MoptError, MoptResult};
use crate::pes::calculator::Calculator;
use crate::pes::registry::CalculatorRequest;

/// The charge model of other atoms than those of the first structure (a fragment of a channel of
/// the mapper, the molecules of an orientation search), fixed at the first structure of them.
#[derive(Debug)]
struct OtherAtoms {
    elements: Vec<Element>,
    charge: i32,
    setup: Arc<EeqbcSetup>,
}

/// The converged state of an earlier structure, with what it belongs to.
#[derive(Debug, Clone)]
struct Previous {
    elements: Vec<Element>,
    spin_charge: SpinCharge,
    coords: Vec<[f64; 3]>,
    /// The batch of evaluations it comes from ([`crate::core_infra::batch`]); a single
    /// evaluation is one of its own.
    batch: u64,
    origin: Origin,
    state: Arc<ScfState>,
}

/// The memory (MB) of the densities kept (the last one is always kept).
const STATES_MEMORY_MB: f64 = 1024.0;

/// The converged states that the next structures start from: those of the last evaluation, or of
/// the last batch of evaluations that ran at the same time (the images of a chain), and those
/// of the batch that runs now; of every job that runs apart its own.
#[derive(Debug, Default)]
struct EarlierStates(std::collections::VecDeque<Previous>);

impl EarlierStates {
    fn memory_mb(state: &ScfState) -> f64 {
        let matrices = match state.density {
            super::density::SpinDensity::Restricted(_) => 1.0,
            super::density::SpinDensity::Collinear { .. } => 2.0,
            super::density::SpinDensity::General { .. } => 6.0,
        };
        let n = state.density.n_ao() as f64;
        matrices * n * n * 8.0 / 1e6
    }

    /// Keep the state of `sys` and drop what no structure starts from any more.
    fn keep(&mut self, sys: &MolecularSystem, coords: &[[f64; 3]], state: ScfState) {
        let now = crate::core_infra::batch::current();
        let before = now.and_then(|_| self.before(now));
        self.0.retain(|p| {
            if p.origin.is_here() {
                now.is_some() && (Some(p.batch) == now || Some(p.batch) == before)
            } else {
                !p.origin.is_over()
            }
        });
        let batch = now.unwrap_or_else(crate::core_infra::batch::next_number);
        self.0.push_back(Previous {
            elements: sys.elements.clone(),
            spin_charge: sys.spin_charge,
            coords: coords.to_vec(),
            batch,
            origin: Origin::here(),
            state: Arc::new(state),
        });
        let mut memory: f64 = self.0.iter().map(|p| Self::memory_mb(&p.state)).sum();
        while self.0.len() > 1 && memory > STATES_MEMORY_MB {
            if let Some(gone) = self.0.pop_front() {
                memory -= Self::memory_mb(&gone.state);
            }
        }
    }

    /// The batch of the last state of this job that is not of the batch `now`.
    fn before(&self, now: Option<u64>) -> Option<u64> {
        let own = self.0.iter().rev().filter(|p| p.origin.is_here());
        own.map(|p| p.batch).find(|b| Some(*b) != now)
    }

    /// The state of the structure nearest to `coords` in the last evaluation or batch, where
    /// all of it has the atoms, charge, multiplicity and reference of `sys`: where two electronic
    /// states are calculated in turn, each starts anew, since a state that is followed through
    /// structures where it is no longer the lowest of its kind ends in an unstable solution.
    /// Never one of the batch that runs now: which of its evaluations is ready first changes
    /// from run to run.
    fn nearest(
        &self,
        sys: &MolecularSystem,
        coords: &[[f64; 3]],
        reference: Reference,
    ) -> Option<Arc<ScfState>> {
        let before = self.before(crate::core_infra::batch::current())?;
        let mut best: Option<(f64, &Previous)> = None;
        for p in self.0.iter().rev() {
            if p.batch != before {
                continue;
            }
            if p.spin_charge != sys.spin_charge
                || p.state.reference != reference
                || p.elements != sys.elements
            {
                return None;
            }
            let d = displacement(&p.coords, coords);
            if best.is_none_or(|(b, _)| d < b) {
                best = Some((d, p));
            }
        }
        best.map(|(_, p)| p.state.clone())
    }
}

/// The solutions of the coupled-perturbed equations of the last Hessian: the start of those of
/// the next Hessian and of the third derivatives.
#[derive(Debug)]
struct ResponseAt {
    elements: Vec<Element>,
    spin_charge: SpinCharge,
    coords: Vec<[f64; 3]>,
    response: KeptResponse,
}

/// The largest displacement of an atom (Bohr) between two structures of which the response of
/// one starts the equations of the other. A start costs one application of the operator and
/// saves, for random displacements of every coordinate of caffeine by up to 0.003, 0.01, 0.03,
/// 0.1 and 0.3 Bohr, 3.7, 2.7, 2.2, 1.2 and 0.5 of 19 to 21 CG iterations.
const RESPONSE_REACH: f64 = 0.1;

/// The largest displacement of an atom from `from` to `to` (Bohr), the centroids put together.
fn displacement(from: &[[f64; 3]], to: &[[f64; 3]]) -> f64 {
    if from.len() != to.len() || to.is_empty() {
        return f64::INFINITY;
    }
    let n = to.len() as f64;
    let mean: [f64; 3] =
        std::array::from_fn(|k| to.iter().zip(from).map(|(a, b)| a[k] - b[k]).sum::<f64>() / n);
    to.iter()
        .zip(from)
        .map(|(a, b)| {
            (0..3)
                .map(|k| (a[k] - b[k] - mean[k]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .fold(0.0, f64::max)
}

/// `<S^2>` is reported again when it has changed by more than this since it was reported last
/// (the six decimals of the log).
pub const SPIN_SQUARE_CHANGE: f64 = 5e-7;

/// The electronic structure of one structure, as the evaluation found it.
#[derive(Debug, Clone)]
pub struct GxtbElectronic {
    /// The hash of the structure ([`structure_hash`]).
    pub hash: u64,
    /// Its charge and multiplicity.
    pub spin_charge: SpinCharge,
    /// The reference of the solution.
    pub reference: Reference,
    /// The energy (Hartree).
    pub energy: f64,
    /// The orbitals with the basis of the structure ([`super::orbitals`]).
    pub orbitals: Orbitals,
    /// The Mulliken charges of the SCF (e; populations in its metric, the charges of the
    /// energy).
    pub mulliken_charges: Vec<f64>,
    /// The EEQ-BC charges of the structure (e).
    pub eeqbc_charges: Vec<f64>,
    /// The reference valence electrons of every atom (`sum n0` of its shells), the zero of
    /// the atomic charges.
    pub reference_electrons: Vec<f64>,
}

/// A solution with the charge model and the geometry layer it was made with.
pub(super) struct Solved {
    /// The charge model.
    pub(super) eeqbc: Arc<EeqbcSetup>,
    /// The geometry layer.
    pub(super) geom: GeometryLayer,
    /// The solution.
    pub(super) solution: scf::ScfSolution,
}

/// A solution with its derivatives with respect to parameters of model substituents
/// ([`Gxtb::cap_point`]).
#[derive(Debug, Clone)]
pub struct CapPoint {
    /// The energy (Hartree).
    pub energy: f64,
    /// Its terms.
    pub terms: TermEnergies,
    /// The gradient (`3N`, Hartree/Bohr).
    pub gradient: Vec<f64>,
    /// The Mulliken charges.
    pub charges: Vec<f64>,
    /// The orbitals.
    pub orbitals: Orbitals,
    /// The derivatives, in the order of the parameters asked for.
    pub derivatives: Vec<CapDerivative>,
}

/// g-xTB 2.0.1 with one of the four references.
#[derive(Debug)]
pub struct Gxtb {
    options: GxtbOptions,
    /// The parameters with the model substituents of the settings.
    params: GxtbParams,
    /// The charge model, fixed at the first structure (fragments frozen).
    eeqbc: Arc<EeqbcSetup>,
    /// The atoms of the first structure (the fragments belong to them).
    elements: Vec<Element>,
    /// The charge models of the other atoms of the run ([`Self::charge_model`]).
    others: Mutex<Vec<OtherAtoms>>,
    previous: Mutex<EarlierStates>,
    /// The response of the last Hessian.
    response: PerJob<Arc<ResponseAt>>,
    notes: Mutex<Vec<String>>,
    /// The stability analysis of the run ([`super::stability`]).
    stability: Mutex<StabilityRun>,
    warnings: Mutex<Vec<String>>,
    /// That the charges are not size consistent for the charged system has been said
    /// ([`EeqbcSetup::separation_warning`]).
    separation_said: AtomicBool,
    /// The notes that a run gets once ([`Self::note_once`]).
    said: Mutex<BTreeSet<String>>,
    /// The electronic structure of the structure evaluated last.
    last: PerJob<Arc<GxtbElectronic>>,
    /// The `<S^2>` reported last, with the state it belongs to.
    spin_said: Mutex<Option<(SpinCharge, Reference, f64)>>,
}

/// The state of the stability analysis of a run.
#[derive(Debug, Clone, Copy, Default)]
struct StabilityRun {
    /// Evaluations since the last analysis (`-stability N`).
    count: usize,
    /// The reference a `-stability_external switch` changed to for the rest of the run.
    switched: Option<Reference>,
    /// An instability led to a broken-symmetry U singlet: later ones that start from the
    /// EEQ-BC charges break the symmetry too.
    broken_symmetry: bool,
    /// That a Fermi smearing is not tested has been said.
    smearing_said: bool,
    /// The first solution has been analysed (`scf_stability=first`).
    first_done: bool,
}

impl Gxtb {
    /// The calculator `request.head` (`gxtb`, `rgxtb`, `ugxtb`, `rogxtb`, `ggxtb`) for a run
    /// starting at `request.system`.
    pub fn from_request(request: &CalculatorRequest<'_>) -> MoptResult<Self> {
        let options = GxtbOptions::parse(request.head, request.options)?;
        Self::new(options, request.system)
    }

    /// The calculator of `options` for a run starting at `sys`.
    pub fn new(options: GxtbOptions, sys: &MolecularSystem) -> MoptResult<Self> {
        check_structure(&options, sys)?;
        let eeqbc = Arc::new(options.eeqbc_setup(sys)?);
        options.texture(sys.n_atoms())?;
        let params = GxtbParams::with_caps(options.caps.clone())?;
        params.caps().numbers(
            &sys.elements
                .iter()
                .map(|e| e.atomic_number())
                .collect::<Vec<_>>(),
        )?;
        Ok(Self {
            params,
            options,
            eeqbc,
            elements: sys.elements.clone(),
            others: Mutex::new(Vec::new()),
            previous: Mutex::new(EarlierStates::default()),
            response: PerJob::default(),
            notes: Mutex::new(Vec::new()),
            stability: Mutex::new(StabilityRun::default()),
            warnings: Mutex::new(Vec::new()),
            separation_said: AtomicBool::new(false),
            said: Mutex::new(BTreeSet::new()),
            last: PerJob::default(),
            spin_said: Mutex::new(None),
        })
    }

    /// The charge model of `sys`: that of the first structure for its atoms, one made from the
    /// settings for other atoms (fixed, as the first, at their first structure). Settings that
    /// name atoms of the first structure do not fit other atoms.
    fn charge_model(&self, sys: &MolecularSystem) -> MoptResult<Arc<EeqbcSetup>> {
        if sys.elements == self.elements {
            return Ok(Arc::clone(&self.eeqbc));
        }
        if self.options.name_atoms() {
            return Err(MoptError::config(format!(
                "{}: eeqbc_fragments, eeqbc_fragment_charges, spin_texture and caps name atoms \
                 of the first structure of the run; this structure has other atoms",
                self.options.name
            )));
        }
        let charge = sys.spin_charge.charge;
        let mut others = self
            .others
            .lock()
            .map_err(|_| MoptError::calc("g-xTB: the charge models are not available"))?;
        if let Some(known) = others
            .iter()
            .find(|o| o.charge == charge && o.elements == sys.elements)
        {
            return Ok(Arc::clone(&known.setup));
        }
        let setup = Arc::new(self.options.eeqbc_setup(sys)?);
        others.push(OtherAtoms {
            elements: sys.elements.clone(),
            charge,
            setup: Arc::clone(&setup),
        });
        Ok(setup)
    }

    /// The settings.
    pub fn options(&self) -> &GxtbOptions {
        &self.options
    }

    fn note(&self, text: String) {
        if let Ok(mut notes) = self.notes.lock() {
            notes.push(text);
        }
    }

    /// A note the run gets once (with `scf_log=all`: every time).
    fn note_once(&self, key: &str, text: String) {
        let new = self
            .said
            .lock()
            .is_ok_and(|mut said| said.insert(key.to_string()));
        if new || self.options.log_all {
            self.note(text);
        }
    }

    /// The electronic structure of `sys`: that of the last evaluation where it was of this
    /// structure (charge and multiplicity included), otherwise from a new SCF (energy only).
    pub fn electronic(&self, sys: &MolecularSystem) -> MoptResult<Arc<GxtbElectronic>> {
        let hash = structure_hash(sys);
        let known = self
            .last
            .get()
            .filter(|e| e.hash == hash && e.spin_charge == sys.spin_charge);
        if let Some(e) = known {
            return Ok(e);
        }
        let (_, electronic) = self
            .compute_keeping(sys, &EvalRequest::ENERGY_ONLY)
            .map_err(|e| with_collision(sys, e))?;
        electronic.ok_or_else(|| {
            MoptError::calc(format!(
                "{}: the orbitals of the structure could not be made",
                self.options.name
            ))
        })
    }

    /// The orbitals of `sys` ([`Self::electronic`]): real for R, U and RO, complex spinors for
    /// G, with the q-vSZP basis of the structure.
    pub fn orbitals(&self, sys: &MolecularSystem) -> MoptResult<Orbitals> {
        Ok(self.electronic(sys)?.orbitals.clone())
    }

    /// Keep the electronic structure of a solution; what the evaluation reports of it.
    fn keep_electronic(
        &self,
        sys: &MolecularSystem,
        geom: &GeometryLayer,
        solution: &scf::ScfSolution,
    ) -> Option<(OrbitalData, Arc<GxtbElectronic>)> {
        let hash = structure_hash(sys);
        let orbitals = match super::orbitals::orbitals_of_solution(geom, solution, hash) {
            Ok(o) => o,
            Err(e) => {
                if let Ok(mut w) = self.warnings.lock() {
                    w.push(format!(
                        "g-xTB: the orbitals of the structure are not kept: {e}"
                    ));
                }
                return None;
            }
        };
        let (homo, lumo) = orbitals.frontier();
        let spin = match solution.reference {
            Reference::Restricted => None,
            _ => Some(orbitals.spin_square()),
        };
        let spin_square = spin.filter(|&value| {
            let mut said = match self.spin_said.lock() {
                Ok(s) => s,
                Err(_) => return true,
            };
            let new = match *said {
                Some((sc, r, last)) => {
                    sc != sys.spin_charge
                        || r != solution.reference
                        || (value - last).abs() > SPIN_SQUARE_CHANGE
                }
                None => true,
            };
            if new {
                *said = Some((sys.spin_charge, solution.reference, value));
            }
            new
        });
        let charges = solution.evaluation.populations.atomic_charges.clone();
        let electronic = GxtbElectronic {
            hash,
            spin_charge: sys.spin_charge,
            reference: solution.reference,
            energy: solution.energies.total(),
            orbitals,
            mulliken_charges: charges.clone(),
            eeqbc_charges: geom.eeqbc.charges.clone(),
            reference_electrons: super::orbitals::reference_electrons(geom),
        };
        let electronic = Arc::new(electronic);
        self.last.set(Some(Arc::clone(&electronic)));
        Some((
            OrbitalData {
                homo_hartree: homo,
                lumo_hartree: lumo,
                atomic_charges: Some(charges),
                spin_square,
                program_output: None,
            },
            electronic,
        ))
    }

    /// One evaluation, with the electronic structure it kept.
    fn compute_keeping(
        &self,
        sys: &MolecularSystem,
        req: &EvalRequest,
    ) -> MoptResult<(EvalOutput, Option<Arc<GxtbElectronic>>)> {
        self.compute_started(sys, req, Start::Usual)
    }

    /// [`Self::compute_keeping`] once more where the coupled-perturbed equations found that the SCF
    /// solution (total energy `energy`, `state`) is a saddle point in the orbitals (`error`): an SCF
    /// that goes on from the structure before does not look at the orbital Hessian and can end at
    /// one, or at one so flat (the turn of the open p shell of a far atom, -4e-6 Hartree) that the
    /// stability analysis lets it pass. The SCF goes down from there along the negative curvature,
    /// or else is started anew, or anew with the second-order method; the first result whose
    /// Hessian exists and whose energy is not above that of the saddle point is taken, and
    /// otherwise `error` stands.
    fn compute_anew(
        &self,
        sys: &MolecularSystem,
        req: &EvalRequest,
        (energy, coords, state): (f64, &[[f64; 3]], ScfState),
        error: MoptError,
    ) -> MoptResult<(EvalOutput, Option<Arc<GxtbElectronic>>)> {
        for start in [Start::Downhill(&state), Start::Anew, Start::SecondOrder] {
            if !matches!(start, Start::Anew) && self.options.scf.temperature != 0.0 {
                continue;
            }
            let Ok(found) = self.compute_started(sys, req, start) else {
                continue;
            };
            let change = found.0.energy.value() - energy;
            if change <= NOT_ABOVE {
                self.note(format!(
                    "Warning: the SCF solution that went on from the structure before is a saddle \
                     point in the orbitals ({error}). {}; the energy of this structure changed by \
                     {change:.3e} Hartree.",
                    match start {
                        Start::Downhill(_) => "The SCF went on downhill to a minimum",
                        Start::SecondOrder => {
                            "The SCF was started anew with the second-order method"
                        }
                        _ => "The SCF was started anew",
                    }
                ));
                return Ok(found);
            }
        }
        if let Ok(mut previous) = self.previous.lock() {
            previous.keep(sys, coords, state);
        }
        Err(error)
    }

    /// One evaluation whose SCF begins as `start` says.
    fn compute_started(
        &self,
        sys: &MolecularSystem,
        req: &EvalRequest,
        start: Start<'_>,
    ) -> MoptResult<(EvalOutput, Option<Arc<GxtbElectronic>>)> {
        let reference = self.switched_reference(check_structure(&self.options, sys)?);
        let eeqbc = self.charge_model(sys)?;
        if let Some(note) = eeqbc.topology_note(sys) {
            self.note(note);
        }
        let params = &self.params;
        let geom = GeometryLayer::build(params, sys, &eeqbc)?;
        if let Some(floor) = &geom.metric_floor {
            let symbols: Vec<&str> = sys.elements.iter().map(|e| e.symbol()).collect();
            self.note(floor.note(&symbols, &geom.coords));
        }
        self.warn_of_separation(sys, &geom, &eeqbc);
        let electrons = electron_count(params, &geom, sys.spin_charge, reference)?;
        let functional = Functional { geom: &geom };
        let guess = match start {
            Start::Usual => self.guess(sys, &geom.coords, reference)?,
            Start::Downhill(state) => Guess::Previous(state.clone()),
            Start::Anew | Start::SecondOrder => self.first_guess(sys.n_atoms(), reference)?,
        };
        let warm = matches!(start, Start::Usual) && matches!(guess, Guess::Previous(_));
        let derivatives = req.need_gradient || req.need_hessian;
        let broken_symmetry = self.options.broken_symmetry
            || (self.stability_run().broken_symmetry && guess == Guess::Eeqbc);
        let mut settings = evaluation_settings(&self.options, req);
        if matches!(start, Start::Downhill(_) | Start::SecondOrder) {
            settings.algorithm = scf::ScfAlgorithm::SecondOrder;
            // What the coupled-perturbed equations take for an instability is followed.
            settings.second_order.stability_tolerance = 0.5 * super::response::CURVATURE_TOLERANCE;
        }
        let solution = match guess {
            // The first structure of G: other starting arrangements of the spins as well.
            Guess::Texture(texture) if self.options.spin_search > 0 => {
                let (solution, lines) = super::spin_search::search(
                    &functional,
                    electrons,
                    &settings,
                    texture,
                    self.options.spin_search,
                )?;
                for line in lines {
                    self.note(line);
                }
                solution
            }
            guess => self.converge(
                &functional,
                (sys.n_atoms(), reference, electrons),
                &settings,
                guess,
                broken_symmetry,
            )?,
        };
        if self.options.log_all || self.scf_is_noteworthy(reference, &solution.report) {
            self.note(solution.report.line(reference));
        }
        let (reference, solution) =
            self.check_stability(&functional, electrons, &settings, solution)?;
        if reference == Reference::Generalized {
            let m = atomic_magnetization(
                &geom.layout,
                &solution.evaluation.populations.shell_magnetization,
            );
            let symbols: Vec<&str> = sys.elements.iter().map(|e| e.symbol()).collect();
            self.note(magnetization_report(&symbols, &m));
        }
        if let Ok(mut previous) = self.previous.lock() {
            previous.keep(sys, &geom.coords, solution.state());
        }
        let gradient = if derivatives {
            Col::from_iter(super::gradient::gradient(
                params,
                &eeqbc,
                &functional,
                &solution,
            )?)
        } else {
            Col::zeros(sys.dof())
        };
        let mut out =
            EvalOutput::energy_gradient(Quantity::new(solution.energies.total()), gradient);
        let (data, electronic) = self
            .keep_electronic(sys, &geom, &solution)
            .map_or((None, None), |(d, e)| (Some(d), Some(e)));
        out.orbitals = data;
        if req.need_hessian {
            let occupied = match reference {
                Reference::Generalized => electrons.total,
                _ => electrons.alpha(),
            };
            let form = self.options.charge_form(sys.n_atoms());
            let room = super::hessian::check_memory(
                reference,
                sys.n_atoms(),
                geom.n_ao(),
                occupied,
                rayon::current_num_threads(),
                form,
                self.options.hessian_memory_gib,
            )?;
            let near = self.near_response(sys, &geom);
            if near.is_none() {
                // Nothing starts from it any more: its memory is free for this Hessian.
                self.keep_response(None);
            }
            let found = match super::hessian::hessian_from(
                params,
                &eeqbc,
                &functional,
                &solution,
                self.options.scf.temperature,
                near.as_ref().map(|r| &r.response),
                if self.options.guess_previous {
                    room
                } else {
                    0.0
                },
                form,
            ) {
                Err(e) if warm && e.to_string().contains(super::response::INDEFINITE) => {
                    let saddle = (
                        solution.energies.total(),
                        &geom.coords[..],
                        solution.state(),
                    );
                    return self.compute_anew(sys, req, saddle, e);
                }
                other => other?,
            };
            self.note_once(
                &format!("Hessian {} {}", reference.letter(), form.name()),
                format!(
                    "g-xTB ({}) Hessian: {} CG iterations of the coupled-perturbed equations in \
                     all{}; derivatives of the charges in the {} form",
                    reference.letter(),
                    found.total_iterations,
                    if near.is_some() {
                        ", started from the last Hessian"
                    } else {
                        ""
                    },
                    form.name()
                ),
            );
            if let Some(response) = found.response {
                self.keep_response(Some(ResponseAt {
                    elements: sys.elements.clone(),
                    spin_charge: sys.spin_charge,
                    coords: geom.coords.clone(),
                    response,
                }));
            }
            let h: Mat<f64> = found.matrix;
            out.hessian_bohr = Some(h);
        }
        Ok((out, electronic))
    }

    /// The model substituents ([`super::caps`]).
    pub fn caps(&self) -> &Caps {
        self.params.caps()
    }

    /// The calculator with other parameters of its model substituents (the same kinds on the same
    /// atoms); the SCF goes on from the previous solution.
    pub fn set_caps(&mut self, caps: Caps) -> MoptResult<()> {
        if caps.atoms() != self.params.caps().atoms() {
            return Err(MoptError::config(format!(
                "{}: the model substituents of a run stay on their atoms",
                self.options.name
            )));
        }
        self.params = GxtbParams::with_caps(caps.clone())?;
        self.options.caps = caps;
        self.last.clear();
        self.response.clear();
        Ok(())
    }

    /// The converged solution at `sys` with what it was made from, as tight as a Hessian needs it.
    pub(super) fn solve(&self, sys: &MolecularSystem) -> MoptResult<Solved> {
        let reference = self.switched_reference(check_structure(&self.options, sys)?);
        let eeqbc = self.charge_model(sys)?;
        let geom = GeometryLayer::build(&self.params, sys, &eeqbc)?;
        let electrons = electron_count(&self.params, &geom, sys.spin_charge, reference)?;
        let guess = self.guess(sys, &geom.coords, reference)?;
        let broken_symmetry = self.options.broken_symmetry
            || (self.stability_run().broken_symmetry && guess == Guess::Eeqbc);
        let solution = self.converge(
            &Functional { geom: &geom },
            (sys.n_atoms(), reference, electrons),
            &evaluation_settings(&self.options, &EvalRequest::ENERGY_GRAD_HESS),
            guess,
            broken_symmetry,
        )?;
        if let Ok(mut previous) = self.previous.lock() {
            previous.keep(sys, &geom.coords, solution.state());
        }
        Ok(Solved {
            eeqbc,
            geom,
            solution,
        })
    }

    /// The solution at `sys` with its derivatives with respect to the parameters `wanted` (kind and
    /// parameter) of the model substituents ([`super::cap_response`]).
    pub fn cap_point(
        &self,
        sys: &MolecularSystem,
        wanted: &[(usize, CapParameter)],
    ) -> MoptResult<CapPoint> {
        let params = &self.params;
        if let Some((kind, _)) = wanted.iter().find(|w| w.0 >= params.caps().kinds().len()) {
            return Err(MoptError::config(format!(
                "{}: there is no kind {} of model substituents",
                self.options.name,
                kind + 1
            )));
        }
        let Solved {
            eeqbc,
            geom,
            solution,
        } = self.solve(sys)?;
        let functional = Functional { geom: &geom };
        let gradient = super::gradient::gradient(params, &eeqbc, &functional, &solution)?;
        let mut derivatives = Vec::new();
        if !wanted.is_empty() {
            let at = Derivatives::new(
                params,
                &eeqbc,
                &functional,
                &solution,
                self.options.scf.temperature,
                self.options.charge_form(sys.n_atoms()),
            )?;
            derivatives = wanted
                .par_iter()
                .map(|&(kind, p)| super::cap_response::derivative(&at, params, &eeqbc, kind, p))
                .collect::<MoptResult<_>>()?;
        }
        Ok(CapPoint {
            energy: solution.energies.total(),
            terms: solution.energies,
            gradient,
            charges: solution.evaluation.populations.atomic_charges.clone(),
            orbitals: super::orbitals::orbitals_of_solution(&geom, &solution, structure_hash(sys))?,
            derivatives,
        })
    }

    /// Keep `response` for later structures (`None`: forget the last one).
    /// Not in a batch: which of its Hessians is ready last changes from run to run.
    fn keep_response(&self, response: Option<ResponseAt>) {
        if crate::core_infra::batch::current().is_none() {
            self.response.set(response.map(Arc::new));
        }
    }

    /// The response of the last Hessian where it is near `geom` ([`RESPONSE_REACH`]) and of the
    /// same charge and multiplicity (not with `guess=eeqbc`).
    fn near_response(
        &self,
        sys: &MolecularSystem,
        geom: &GeometryLayer,
    ) -> Option<Arc<ResponseAt>> {
        if !self.options.guess_previous {
            return None;
        }
        let last = self.response.get()?;
        (last.elements == sys.elements
            && last.spin_charge == sys.spin_charge
            && displacement(&last.coords, &geom.coords) <= RESPONSE_REACH)
            .then_some(last)
    }

    /// The third derivatives of the energy at `sys` along `patterns` for `triples`
    /// ([`super::cubic::cubic_contractions`]).
    fn third_derivatives(
        &self,
        sys: &MolecularSystem,
        patterns: &[Col<f64>],
        triples: &[[usize; 3]],
    ) -> MoptResult<Vec<f64>> {
        let reference = self.switched_reference(check_structure(&self.options, sys)?);
        let params = &self.params;
        let eeqbc = self.charge_model(sys)?;
        let geom = GeometryLayer::build(params, sys, &eeqbc)?;
        let electrons = electron_count(params, &geom, sys.spin_charge, reference)?;
        let functional = Functional { geom: &geom };
        let guess = self.guess(sys, &geom.coords, reference)?;
        let broken_symmetry = self.options.broken_symmetry
            || (self.stability_run().broken_symmetry && guess == Guess::Eeqbc);
        let solution = self.converge(
            &functional,
            (sys.n_atoms(), reference, electrons),
            &evaluation_settings(&self.options, &EvalRequest::ENERGY_GRAD_HESS),
            guess,
            broken_symmetry,
        )?;
        let patterns: Vec<Vec<f64>> = patterns
            .iter()
            .map(|p| p.iter().copied().collect())
            .collect();
        let near = self.near_response(sys, &geom);
        let form = self.options.charge_form(sys.n_atoms());
        let (values, iterations) = super::cubic::cubic_contractions_from(
            params,
            &eeqbc,
            &functional,
            &solution,
            self.options.scf.temperature,
            &patterns,
            triples,
            near.as_ref().map(|r| &r.response),
            form,
        )?;
        self.note_once(
            &format!("third {} {}", reference.letter(), form.name()),
            format!(
                "g-xTB ({}) third derivatives: {iterations} CG iterations of the \
                 coupled-perturbed equations of {} patterns{}; derivatives of the charges in the \
                 {} form",
                reference.letter(),
                patterns.len(),
                if near.is_some() {
                    ", started from the last Hessian"
                } else {
                    ""
                },
                form.name()
            ),
        );
        Ok(values)
    }

    /// Whether an SCF has something to say with `scf_log=quiet`: an instability was followed, the
    /// mixer of R and U (`scf=auto`) stalled and the second-order method took over, or the Newton
    /// steps did not converge on a flat mode and its valley was followed.
    fn scf_is_noteworthy(&self, reference: Reference, report: &scf::ScfReport) -> bool {
        let mixed = matches!(reference, Reference::Restricted | Reference::Unrestricted)
            && self.options.scf.algorithm == scf::ScfAlgorithm::Auto;
        report.stability_restarts > 0
            || (mixed && report.newton_steps > 0)
            || report.flat_mode.is_some()
    }

    /// Warn once of charges that are not size consistent ([`EeqbcSetup::separation_warning`]).
    fn warn_of_separation(&self, sys: &MolecularSystem, geom: &GeometryLayer, eeqbc: &EeqbcSetup) {
        if self.separation_said.load(Ordering::Relaxed) {
            return;
        }
        let Some(text) = eeqbc.separation_warning(&geom.eeqbc, sys.spin_charge.charge) else {
            return;
        };
        if !self.separation_said.swap(true, Ordering::Relaxed) {
            if let Ok(mut warnings) = self.warnings.lock() {
                warnings.push(text);
            }
        }
    }

    /// The reference of this structure: that of the options, or the one a
    /// `-stability_external switch` changed to.
    fn switched_reference(&self, reference: Reference) -> Reference {
        self.stability_run().switched.unwrap_or(reference)
    }

    /// The state of the stability analysis.
    fn stability_run(&self) -> StabilityRun {
        self.stability.lock().map(|run| *run).unwrap_or_default()
    }

    /// Whether the stability analysis can change what the next evaluation starts from or is
    /// (`-stability N`, `scf_stability=follow`).
    fn stability_acts(&self) -> bool {
        let st = self.options.stability;
        st.every > 0 || st.mode == Some(StabilityMode::Follow)
    }

    /// The stability analysis of `solution` where it is due ([`StabilitySettings`],
    /// [`stability::stabilize`]): what it found goes to the notes; a stabler solution replaces
    /// `solution`, and with `-stability_external switch` its reference is that of the rest of
    /// the run. Returns the reference and the solution the evaluation continues with.
    fn check_stability(
        &self,
        functional: &Functional<'_>,
        electrons: ElectronCount,
        settings: &scf::ScfSettings,
        solution: scf::ScfSolution,
    ) -> MoptResult<(Reference, scf::ScfSolution)> {
        let st: StabilitySettings = self.options.stability;
        let by_count = st.every > 0
            && self.stability.lock().is_ok_and(|mut run| {
                run.count += 1;
                if run.count >= st.every {
                    run.count = 0;
                    true
                } else {
                    false
                }
            });
        let mode = st.mode_of(solution.reference);
        let first = mode == StabilityMode::First
            && self
                .stability
                .lock()
                .is_ok_and(|mut run| !std::mem::replace(&mut run.first_done, true));
        if !by_count && (mode == StabilityMode::Off || (mode == StabilityMode::First && !first)) {
            return Ok((solution.reference, solution));
        }
        // The default of RO and G says nothing about a smearing it does not test.
        if settings.temperature > 0.0 && first && st.mode.is_none() {
            return Ok((solution.reference, solution));
        }
        if settings.temperature > 0.0
            && self
                .stability
                .lock()
                .is_ok_and(|mut run| std::mem::replace(&mut run.smearing_said, true))
        {
            return Ok((solution.reference, solution));
        }
        // The first solution of G is followed (its evaluations are made in order); one of
        // another reference is only described, so that the images of a chain, evaluated in
        // any order, do not depend on which came first.
        let follow = by_count
            || mode == StabilityMode::Follow
            || (first && solution.reference == Reference::Generalized);
        let external = match st.external {
            // scf_stability=report changes nothing.
            ExternalMode::Switch if !follow => ExternalMode::Report,
            mode => mode,
        };
        let found = stability::stabilize(
            functional,
            electrons,
            settings,
            solution,
            external,
            follow,
            mode != StabilityMode::Off,
        )?;
        for line in found.lines {
            self.note(line);
        }
        let solution = found.solution;
        if found.changed {
            if let Ok(mut run) = self.stability.lock() {
                if found.switched.is_some() {
                    run.switched = found.switched;
                }
                run.broken_symmetry |=
                    solution.reference == Reference::Unrestricted && electrons.unpaired == 0;
            }
        }
        Ok((solution.reference, solution))
    }

    /// [`scf::solve`] from `guess` for `(atoms, reference, electrons)`; where that does not
    /// converge, what has not been tried yet: from the start of a first structure (the solution
    /// of the structure before can lie on the far side of a crossing of states), then with the
    /// second-order method from the beginning instead of after a stalled mixer. A calculation
    /// that converges is the one it was.
    fn converge(
        &self,
        functional: &Functional<'_>,
        (atoms, reference, electrons): (usize, Reference, ElectronCount),
        settings: &scf::ScfSettings,
        guess: Guess,
        broken_symmetry: bool,
    ) -> MoptResult<scf::ScfSolution> {
        let warm = matches!(guess, Guess::Previous(_));
        let solve = |settings: &scf::ScfSettings, guess: Guess| {
            scf::solve(
                functional,
                reference,
                electrons,
                settings,
                guess,
                broken_symmetry,
            )
        };
        let first = match solve(settings, guess) {
            Err(e @ MoptError::Calculator(_)) => e,
            other => return other,
        };
        let fresh = || -> MoptResult<Guess> {
            Ok(match reference {
                Reference::Generalized => Guess::Texture(self.options.texture(atoms)?),
                _ => Guess::Eeqbc,
            })
        };
        if warm {
            if let Ok(solution) = solve(settings, fresh()?) {
                self.note(format!(
                    "g-xTB ({}): the SCF from the solution of the structure before failed \
                     ({first}); it was started anew and converged",
                    reference.letter()
                ));
                return Ok(solution);
            }
        }
        if settings.algorithm == scf::ScfAlgorithm::Auto && settings.temperature == 0.0 {
            let second = scf::ScfSettings {
                algorithm: scf::ScfAlgorithm::SecondOrder,
                ..*settings
            };
            if let Ok(solution) = solve(&second, fresh()?) {
                self.note(format!(
                    "g-xTB ({}): the SCF failed ({first}); it converged with the second-order \
                     method from the beginning",
                    reference.letter()
                ));
                return Ok(solution);
            }
        }
        Err(first)
    }

    /// Where the SCF of `sys` starts.
    fn guess(
        &self,
        sys: &MolecularSystem,
        coords: &[[f64; 3]],
        reference: Reference,
    ) -> MoptResult<Guess> {
        if self.options.guess_previous {
            let states = self
                .previous
                .lock()
                .map_err(|_| MoptError::calc("g-xTB: the previous SCF states are not available"))?;
            if let Some(state) = states.nearest(sys, coords, reference) {
                drop(states);
                return Ok(Guess::Previous((*state).clone()));
            }
        }
        self.first_guess(sys.n_atoms(), reference)
    }

    /// Where the SCF of a first structure of `atoms` atoms starts.
    fn first_guess(&self, atoms: usize, reference: Reference) -> MoptResult<Guess> {
        Ok(if reference == Reference::Generalized {
            Guess::Texture(self.options.texture(atoms)?)
        } else {
            Guess::Eeqbc
        })
    }
}

/// Where the SCF of an evaluation begins.
#[derive(Debug, Clone, Copy)]
enum Start<'a> {
    /// From the structure before where there is one ([`Gxtb::guess`]).
    Usual,
    /// From this solution, a saddle point in the orbitals, with the second-order method that
    /// follows negative curvatures.
    Downhill(&'a ScfState),
    /// As for a first structure.
    Anew,
    /// As for a first structure, with the second-order method.
    SecondOrder,
}

/// Largest energy (Hartree) by which an SCF solution may lie above another one and still count as
/// not above it.
const NOT_ABOVE: f64 = 1e-8;

/// The largest SCF accuracy (the scale of the thresholds, [`scf::ScfSettings::accuracy`]) of an
/// evaluation with a gradient. The gradient formula assumes stationarity; its error is first
/// order in the SCF residual, the energy's second order. Measured against accuracy 1e-6
/// (test `the_gradient_error_follows_the_scf_accuracy` in [`super::gradient`], from the
/// EEQ-BC start): the largest gradient error over water, O2 (U, G), \[CuCl4\]2- and caffeine is
/// 4.4e-5 Eh/Bohr at accuracy 1 (the program's default; caffeine), 1.8e-5 at 0.1, 1.9e-6 at
/// 0.01 and 1.6e-7 at 0.001 (caffeine: 10, 11, 13 and 15 SCF iterations from the EEQ-BC
/// start). 1e-3 keeps the error two orders below the tightest optimization criteria (`TIGHT`:
/// rms force 1e-5) and at the 1e-7 of the gates, at a cost of a few iterations.
pub const GRADIENT_ACCURACY: f64 = 1e-3;

/// The SCF settings of one evaluation: the options' settings, with the accuracy tightened to
/// at least [`GRADIENT_ACCURACY`] where derivatives are asked for (a tighter user accuracy is
/// kept).
/// The EEQ-BC charges (e) of `sys` with the charge model of the g-xTB calculator `name`
/// (`gxtb`, `rgxtb`, ...) and `options`, made for `sys` (no SCF): the charges of its q-vSZP
/// basis.
pub fn eeqbc_charges(
    name: &str,
    options: &crate::pes::registry::CalculatorOptions,
    sys: &MolecularSystem,
) -> MoptResult<Vec<f64>> {
    let gxtb = GxtbOptions::parse(name, options)?;
    let setup = gxtb.eeqbc_setup(sys)?;
    let numbers: Vec<u8> = sys.elements.iter().map(|e| e.atomic_number()).collect();
    let x = sys.coords_flat_bohr();
    let coords: Vec<[f64; 3]> = (0..sys.n_atoms())
        .map(|a| [x[3 * a], x[3 * a + 1], x[3 * a + 2]])
        .collect();
    Ok(super::eeqbc::solve(
        GxtbParams::get()?,
        &setup,
        &numbers,
        &coords,
        sys.spin_charge.charge,
    )?
    .charges)
}

/// `e`, with the closest atoms named where two atoms are on top of each other.
fn with_collision(sys: &MolecularSystem, e: MoptError) -> MoptError {
    let symbols: Vec<&str> = sys.elements.iter().map(|x| x.symbol()).collect();
    let flat = sys.coords_flat_bohr();
    let coords: Vec<[f64; 3]> = (0..sys.n_atoms())
        .map(|a| [flat[3 * a], flat[3 * a + 1], flat[3 * a + 2]])
        .collect();
    match super::metric_floor::collision(&symbols, &coords) {
        Some(text) => e.context(text),
        None => e,
    }
}

fn scf_settings(options: &GxtbOptions, derivatives: bool) -> scf::ScfSettings {
    let mut settings = options.scf;
    if derivatives {
        settings.accuracy = settings.accuracy.min(GRADIENT_ACCURACY);
    }
    settings
}

/// The largest SCF accuracy of an evaluation with a Hessian or with third derivatives: their
/// error is first order in the SCF residual too, with larger factors than the gradient's (test
/// `the_hessian_error_follows_the_scf_accuracy`).
pub const HESSIAN_ACCURACY: f64 = 1e-5;

/// The SCF settings of an evaluation that asks for `req`: [`scf_settings`], for a Hessian with
/// the accuracy tightened to at least [`HESSIAN_ACCURACY`].
fn evaluation_settings(options: &GxtbOptions, req: &EvalRequest) -> scf::ScfSettings {
    let mut settings = scf_settings(options, req.need_gradient || req.need_hessian);
    if req.need_hessian {
        settings.accuracy = settings.accuracy.min(HESSIAN_ACCURACY);
    }
    settings
}

/// Check that `sys` can be computed and return its reference.
fn check_structure(options: &GxtbOptions, sys: &MolecularSystem) -> MoptResult<Reference> {
    if sys.has_pbc() {
        return Err(MoptError::unsupported(format!(
            "{}: g-xTB is built in for molecules only, not for periodic cells",
            options.name
        )));
    }
    for e in &sys.elements {
        GxtbParams::check_element(e.atomic_number())?;
    }
    sys.spin_charge
        .check_electrons(&sys.elements)
        .map_err(|e| e.context(options.name))?;
    options.reference_for(sys.spin_charge)
}

/// The valence electrons of `geom` with `spin` (`sum Z_l - Q`), checked against the
/// multiplicity, the reference and the size of the basis ([`ElectronCount::check`]).
fn electron_count(
    params: &GxtbParams,
    geom: &GeometryLayer,
    spin: SpinCharge,
    reference: Reference,
) -> MoptResult<ElectronCount> {
    let electrons = ElectronCount::of_structure(params, &geom.layout, spin)?;
    electrons.check(reference, geom.n_ao())?;
    Ok(electrons)
}

impl Calculator for Gxtb {
    fn name(&self) -> &str {
        self.options.name
    }

    fn description(&self) -> String {
        format!(
            "{}: g-xTB 2.0.1 (preliminary) built into mopt-rs {} (new code after gxtb-rs 0.5.2, \
             parameters of axtb 0.2.0); reference {}{}; EEQ-BC {}; analytic gradient and Hessian",
            self.options.name,
            crate::VERSION,
            match self.options.reference {
                super::options::ReferenceChoice::Fixed(r) => r.letter().to_string(),
                super::options::ReferenceChoice::Auto { .. } =>
                    "R for singlets, U otherwise".to_string(),
            },
            self.stability_run()
                .switched
                .map_or_else(String::new, |r| format!(
                    ", switched to {} (-stability_external switch)",
                    r.letter()
                )),
            match self.eeqbc.model {
                super::eeqbc::EeqbcModel::Switching { stiffness } => format!(
                    "switching (size-consistent, s = {stiffness:e}; not the official program's \
                     model)"
                ),
                super::eeqbc::EeqbcModel::Fragment => "per fragment".to_string(),
                super::eeqbc::EeqbcModel::Original =>
                    "original (the official 2.0.1 model)".to_string(),
            }
        )
    }

    fn citations(&self) -> Vec<String> {
        vec![
            "T. Froitzheim, M. Mueller, A. Hansen, S. Grimme, ChemRxiv 2025, \
             doi:10.26434/chemrxiv-2025-bjxvt (g-xTB)"
                .to_string(),
            "M. Mueller, A. Hansen, S. Grimme, J. Chem. Phys. 2023, 159, 164108 (q-vSZP basis)"
                .to_string(),
            "T. Froitzheim, M. Mueller, A. Hansen, S. Grimme, J. Chem. Phys. 2025, 162, 214109 \
             (EEQ-BC charges)"
                .to_string(),
        ]
    }

    fn evaluate(&self, sys: &MolecularSystem, req: &EvalRequest) -> MoptResult<EvalOutput> {
        if req.excited_state > 0 {
            return Err(MoptError::unsupported(format!(
                "{}: no excited states",
                self.options.name
            )));
        }
        // Where two atoms are on top of each other the error says so.
        self.compute_keeping(sys, req)
            .map(|(out, _)| out)
            .map_err(|e| with_collision(sys, e))
    }

    /// The Hessian of [`super::hessian`] (every reference and charge model).
    fn analytic_hessian(&self) -> bool {
        true
    }

    /// Analytic for every reference and charge model ([`super::cubic`]).
    fn cubic_contractions(
        &self,
        sys: &MolecularSystem,
        patterns: &[Col<f64>],
        triples: &[[usize; 3]],
    ) -> MoptResult<Option<Vec<f64>>> {
        self.third_derivatives(sys, patterns, triples).map(Some)
    }

    fn uses_electrons(&self) -> bool {
        true
    }

    fn orbitals(&self, sys: &MolecularSystem) -> MoptResult<Option<Orbitals>> {
        Gxtb::orbitals(self, sys).map(Some)
    }

    fn interaction_terms(
        &self,
        sys: &MolecularSystem,
        fragments: &[crate::pes::fragments::Fragment],
    ) -> MoptResult<Option<crate::pes::fragments::InteractionTerms>> {
        self.decompose(sys, fragments).map(|e| Some(e.terms()))
    }

    /// The parameters of every kind of model substituents ([`super::caps`]).
    fn parameter_derivatives(
        &self,
        sys: &MolecularSystem,
    ) -> MoptResult<Vec<crate::pes::calculator::ParameterDerivative>> {
        let kinds = self.params.caps().kinds();
        // The p shell of hydrogen does not exist: the pi scale of such a kind does nothing.
        let wanted: Vec<(usize, CapParameter)> = (0..kinds.len())
            .flat_map(|k| CapParameter::ALL.into_iter().map(move |p| (k, p)))
            .collect();
        if wanted.is_empty() {
            return Ok(Vec::new());
        }
        let at = self.cap_point(sys, &wanted)?;
        Ok(wanted
            .iter()
            .zip(at.derivatives)
            .map(
                |(&(group, p), d)| crate::pes::calculator::ParameterDerivative {
                    group,
                    parameter: CapParameter::ALL.iter().position(|q| *q == p).unwrap_or(0),
                    name: p.name().to_string(),
                    value: kinds[group].get(p),
                    d_energy: d.energy,
                    d_gradient: faer::Col::from_fn(d.gradient.len(), |i| d.gradient[i]),
                    d_orbital_energies: d.orbital_energies,
                },
            )
            .collect())
    }

    fn orbital_basis(&self) -> bool {
        true
    }

    /// The charge model fixed at the first structure (its fragments).
    fn setup_identity(&self) -> Option<String> {
        Some(format!("{:?}", self.eeqbc))
    }

    /// G follows its branch of solutions from structure to structure; with `-stability N` and
    /// `scf_stability=follow` the evaluations that are tested, and what the later ones start
    /// from, follow their order.
    fn evaluates_in_order(&self) -> bool {
        self.options.reference == super::options::ReferenceChoice::Fixed(Reference::Generalized)
            || self.stability_acts()
    }

    /// The solutions are analysed with `-stability N` ([`super::stability`]).
    fn checks_stability(&self) -> bool {
        true
    }

    fn take_warnings(&self) -> Vec<String> {
        self.warnings
            .lock()
            .map(|mut kept| std::mem::take(&mut *kept))
            .unwrap_or_default()
    }

    fn take_notes(&self) -> Vec<String> {
        self.notes
            .lock()
            .map(|mut kept| std::mem::take(&mut *kept))
            .unwrap_or_default()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom};
    use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};

    fn water(multiplicity: u32, charge: i32) -> MolecularSystem {
        let o = Element::parse_token("O").unwrap();
        let h = Element::parse_token("H").unwrap();
        MolecularSystem::new(
            vec![o, h, h],
            &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            SpinCharge {
                charge,
                multiplicity,
            },
            None,
        )
        .unwrap()
    }

    fn with(extra: &[(&str, &str)]) -> CalculatorOptions {
        CalculatorOptions {
            extra: extra
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect(),
            ..CalculatorOptions::default()
        }
    }

    /// The SCF starts from the last structure, in a batch from the nearest structure of the batch
    /// before, never from one of the same batch, and anew where another state was in between.
    #[test]
    fn the_scf_starts_from_the_last_evaluation_or_batch_of_its_state() {
        let options = GxtbOptions::parse("gxtb", &with(&[])).unwrap();
        let calc = Gxtb::new(options, &water(1, 0)).unwrap();
        let moved = |by: f64, charge: i32, multiplicity: u32| {
            let sys = water(multiplicity, charge);
            let mut x = sys.coords_flat_bohr();
            x[3] += by;
            sys.with_flat_coords_bohr(&x).unwrap()
        };
        let run = |by: f64, q: i32, m: u32| {
            calc.evaluate(&moved(by, q, m), &EvalRequest::ENERGY_ONLY)
                .unwrap();
        };
        let start = |by: f64, q: i32, m: u32| {
            let sys = moved(by, q, m);
            let coords: Vec<[f64; 3]> = (0..3)
                .map(|a| sys.position(crate::domain::AtomId::new(a)).value())
                .collect();
            let reference = if m == 1 {
                Reference::Restricted
            } else {
                Reference::Unrestricted
            };
            calc.guess(&sys, &coords, reference).unwrap()
        };
        let kept = || -> Vec<Guess> {
            let states = calc.previous.lock().unwrap();
            let guess = |p: &Previous| Guess::Previous((*p.state).clone());
            states.0.iter().map(guess).collect()
        };
        assert_eq!(start(0.0, 0, 1), Guess::Eeqbc);
        run(0.0, 0, 1);
        run(0.3, 0, 1);
        // Single evaluations: the last one, however far.
        assert_eq!(kept().len(), 1);
        assert_eq!(start(0.0, 0, 1), kept()[0]);
        assert_eq!(start(0.0, 1, 2), Guess::Eeqbc);
        run(0.0, 1, 2);
        assert_eq!(start(0.0, 0, 1), Guess::Eeqbc);
        // Batches of one state: the nearest of the batch before.
        let first = crate::core_infra::batch::Batch::new();
        for by in [0.0, 0.3] {
            first.run(|| run(by, 0, 1));
        }
        let second = crate::core_infra::batch::Batch::new();
        second.run(|| {
            run(0.25, 0, 1);
            let kept = kept();
            assert_eq!(kept.len(), 3);
            assert_eq!(start(0.02, 0, 1), kept[0]);
            assert_eq!(start(0.25, 0, 1), kept[1]);
            // A batch of two states: neither starts from it.
            run(0.0, 1, 2);
        });
        crate::core_infra::batch::Batch::new().run(|| {
            assert_eq!(start(0.25, 0, 1), Guess::Eeqbc);
            assert_eq!(start(0.0, 1, 2), Guess::Eeqbc);
        });
    }

    /// The five names are registered; every one has an analytic Hessian and third derivatives
    /// (water: the translations are null vectors of both).
    #[test]
    fn the_five_names_have_hessians_and_third_derivatives() {
        let registry = CalculatorRegistry::native();
        let sys = water(1, 0);
        for name in super::super::NAMES {
            let calc = registry.create(name, &with(&[]), &sys).unwrap();
            assert_eq!(calc.name(), name);
            assert!(calc.uses_electrons());
            assert!(calc.analytic_hessian());
            let out = calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS).unwrap();
            let h = out.hessian_bohr.unwrap();
            for x in 0..9 {
                for k in 0..3 {
                    let t: f64 = (0..3).map(|b| h[(x, 3 * b + k)]).sum();
                    assert!(t.abs() < 1e-8, "{name}: {t:e}");
                }
            }
            let stretch = Col::from_fn(9, |i| f64::from(u8::from(i == 3)));
            let shift = Col::from_fn(9, |i| f64::from(u8::from(i % 3 == 0)));
            let third = calc
                .cubic_contractions(&sys, &[stretch, shift], &[[0, 0, 0], [0, 0, 1]])
                .unwrap()
                .unwrap();
            assert!(third[0].abs() > 0.1 && third[1].abs() < 1e-7, "{third:?}");
        }
        let g = registry.create("ggxtb", &with(&[]), &sys).unwrap();
        assert!(g.evaluates_in_order());
        assert!(registry
            .create("ugxtb", &with(&[]), &sys)
            .map(|c| !c.evaluates_in_order())
            .unwrap());
    }

    /// The coupled-perturbed equations of a Hessian start from those of the last one where it is
    /// near (R, U, RO, G), and those of the third derivatives from the Hessian of their structure
    /// (less than half of the CG iterations left); a far structure and `guess=eeqbc` start them
    /// from zero; the results are those of a calculator that has computed nothing before (1e-8;
    /// the SCF starts differ).
    #[test]
    fn the_last_hessian_starts_the_next_one() {
        let registry = CalculatorRegistry::native();
        let moved = |sys: &MolecularSystem, size: f64| {
            let x = sys.coords_flat_bohr();
            let y = Col::from_fn(9, |i| x[i] + size * ((i * i + 1) as f64).sin());
            sys.with_flat_coords_bohr(&y).unwrap()
        };
        let iterations = |notes: &[String], what: &str| -> (usize, bool) {
            let line = notes.iter().find(|n| n.contains(what)).unwrap();
            let count = line.split(" CG iterations").next().unwrap();
            (
                count.rsplit(' ').next().unwrap().parse().unwrap(),
                line.contains("started from the last Hessian"),
            )
        };
        for (name, sys) in [
            ("rgxtb", water(1, 0)),
            ("ugxtb", water(2, 1)),
            ("rogxtb", water(2, 1)),
            ("ggxtb", water(2, 1)),
        ] {
            let all = [("scf_log", "all")];
            let calc = registry.create(name, &with(&all), &sys).unwrap();
            let run = |calc: &dyn Calculator, sys: &MolecularSystem| {
                let out = calc.evaluate(sys, &EvalRequest::ENERGY_GRAD_HESS).unwrap();
                let (count, started) = iterations(&calc.take_notes(), "Hessian:");
                (out.hessian_bohr.unwrap(), count, started)
            };
            let third = |calc: &dyn Calculator, sys: &MolecularSystem| {
                let pattern = Col::from_fn(9, |i| ((3 * i + 1) as f64).cos());
                let v = calc
                    .cubic_contractions(sys, &[pattern], &[[0, 0, 0]])
                    .unwrap()
                    .unwrap();
                let (count, started) = iterations(&calc.take_notes(), "third derivatives:");
                (v[0], count, started)
            };
            assert!(!run(calc.as_ref(), &sys).2, "{name}");
            let mut line = String::new();
            for (size, near) in [(0.002, true), (0.02, true), (0.5, false)] {
                let at = moved(&sys, size);
                let (h, count, started) = run(calc.as_ref(), &at);
                assert_eq!(started, near, "{name} {size}");
                let fresh = registry.create(name, &with(&all), &at).unwrap();
                let (cold, most, from) = run(fresh.as_ref(), &at);
                assert!(!from);
                let mut dev = 0.0_f64;
                for y in 0..9 {
                    for x in 0..9 {
                        dev = dev.max((h[(x, y)] - cold[(x, y)]).abs());
                    }
                }
                line += &format!(" {size}: {most} -> {count} ({dev:.1e})");
                // The SCF of the second structure starts elsewhere: 1e-8 is its accuracy.
                assert!(count <= most && dev <= 1e-8, "{name}:{line}");
                // The third derivatives from the Hessian of the same structure.
                let (a, some, started) = third(calc.as_ref(), &at);
                assert!(started, "{name}");
                let other = registry.create(name, &with(&all), &at).unwrap();
                let (b, most, from) = third(other.as_ref(), &at);
                assert!(!from && 2 * some < most, "{name}: {some} {most}");
                line += &format!(", third derivatives {most} -> {some} ({:.1e});", a - b);
                assert!((a - b).abs() <= 1e-7 * b.abs().max(1.0), "{name}:{line}");
            }
            println!("{name}: CG iterations, cold -> started:{line}");
            if name != "ggxtb" {
                let calc = registry
                    .create(name, &with(&[("guess", "eeqbc"), ("scf_log", "all")]), &sys)
                    .unwrap();
                run(calc.as_ref(), &sys);
                assert!(!run(calc.as_ref(), &sys).2 && !third(calc.as_ref(), &sys).2);
            }
        }
    }

    /// `eeqbc_hessian`: `auto` takes the stored form of the derivatives of the charges below its
    /// threshold, `stored` and `adjoint` what they say (the notes tell which, for Hessians and
    /// third derivatives), with the same results.
    #[test]
    fn the_form_of_the_charge_derivatives_follows_the_setting() {
        let registry = CalculatorRegistry::native();
        let sys = water(2, 1);
        let pattern = Col::from_fn(9, |i| ((3 * i + 1) as f64).cos());
        let mut results: Vec<(Mat<f64>, f64)> = Vec::new();
        for (value, form) in [
            (None, "stored"),
            (Some("auto"), "stored"),
            (Some("stored"), "stored"),
            (Some("adjoint"), "adjoint"),
        ] {
            let mut extra: Vec<(&str, &str)> =
                value.map(|v| ("eeqbc_hessian", v)).into_iter().collect();
            extra.push(("scf_log", "all"));
            let calc = registry.create("ugxtb", &with(&extra), &sys).unwrap();
            let h = calc
                .evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS)
                .unwrap()
                .hessian_bohr
                .unwrap();
            let third = calc
                .cubic_contractions(&sys, std::slice::from_ref(&pattern), &[[0, 0, 0]])
                .unwrap()
                .unwrap()[0];
            let notes = calc.take_notes();
            let told = format!("derivatives of the charges in the {form} form");
            for what in ["Hessian:", "third derivatives:"] {
                let line = notes.iter().find(|n| n.contains(what)).unwrap();
                assert!(line.ends_with(&told), "{value:?}: {line}");
            }
            results.push((h, third));
        }
        let (a, b) = (&results[0], &results[3]);
        let mut dev = 0.0_f64;
        for y in 0..9 {
            for x in 0..9 {
                dev = dev.max((a.0[(x, y)] - b.0[(x, y)]).abs());
            }
        }
        println!("{dev:.1e} {:.1e}", a.1 - b.1);
        assert!(dev <= 1e-11 && (a.1 - b.1).abs() <= 1e-11 * a.1.abs().max(1.0));
    }

    /// Energies and gradients of the four references through the calculator; the second
    /// evaluation starts from the first's density and gives the same energy; G writes its
    /// magnetization; the gradient sums to zero.
    #[test]
    fn the_four_references_give_energies_and_gradients() {
        let registry = CalculatorRegistry::native();
        let cases = [
            ("rgxtb", water(1, 0)),
            ("ugxtb", water(2, 1)),
            ("rogxtb", water(2, 1)),
            ("ggxtb", water(2, 1)),
            ("gxtb", water(1, 0)),
        ];
        let mut energies = Vec::new();
        for (name, sys) in cases {
            let calc = registry
                .create(name, &with(&[("scf_log", "all")]), &sys)
                .unwrap();
            let first = calc.evaluate(&sys, &EvalRequest::ENERGY_ONLY).unwrap();
            let again = calc.evaluate(&sys, &EvalRequest::ENERGY_ONLY).unwrap();
            let (a, b) = (first.energy.value(), again.energy.value());
            let notes = calc.take_notes();
            println!("{name}: {a:.10} {b:.10}\n{}", notes.join("\n"));
            assert!(a.is_finite() && (a - b).abs() < 1e-8, "{name}: {a} {b}");
            assert!(notes.iter().any(|n| n.contains("SCF:")), "{notes:?}");
            if name == "ggxtb" {
                assert!(notes.iter().any(|n| n.contains("atomic magnetization")));
            }
            let out = calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD).unwrap();
            let g = &out.gradient_bohr;
            assert_eq!(g.nrows(), 9);
            let drift: f64 = (0..3)
                .map(|k| (0..3).map(|a| g[3 * a + k]).sum::<f64>().abs())
                .fold(0.0, f64::max);
            let size = g.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            println!("{name}: gradient {size:.6e}, sum {drift:.1e}");
            assert!(size > 1e-3 && drift < 1e-10, "{name}: {size:e} {drift:e}");
            assert!((out.energy.value() - a).abs() < 1e-8, "{name}");
            energies.push(a);
        }
        // RO above U for the cation; gxtb (R for the singlet) equals rgxtb.
        assert!(energies[2] >= energies[1] - 1e-10);
        assert!((energies[0] - energies[4]).abs() < 1e-10);
    }

    /// Other atoms than those of the first structure, as the fragments of a dissociation channel
    /// of the mapper: the results are those of a calculator of their own, for every reference, and
    /// the first atoms are computed as before. Settings that name atoms of the first structure
    /// do not fit other atoms.
    #[test]
    fn other_atoms_than_the_first_structure_are_computed() {
        let registry = CalculatorRegistry::native();
        let molecule = |symbols: &[&str], x: &[[f64; 3]], spin: (i32, u32)| {
            MolecularSystem::new(
                symbols
                    .iter()
                    .map(|s| Element::parse_token(s).unwrap())
                    .collect(),
                &positions::<Angstrom>(x),
                SpinCharge::new(spin.0, spin.1),
                None,
            )
            .unwrap()
        };
        let hf = molecule(&["H", "F"], &[[0.0; 3], [0.0, 0.0, 0.92]], (0, 1));
        let radical = molecule(&["O", "H"], &[[0.0; 3], [0.0, 0.0, 0.97]], (0, 2));
        let cation = molecule(&["O", "H"], &[[0.0; 3], [0.0, 0.0, 1.03]], (1, 3));
        for (name, first, others) in [
            ("rgxtb", water(1, 0), vec![&hf]),
            ("ugxtb", water(1, 0), vec![&hf, &radical, &cation]),
            ("rogxtb", water(1, 0), vec![&hf, &radical, &cation]),
            ("ggxtb", water(2, 1), vec![&radical, &cation]),
            ("gxtb", water(1, 0), vec![&hf, &radical]),
        ] {
            let calc = registry.create(name, &with(&[]), &first).unwrap();
            let energy_of = |sys: &MolecularSystem| {
                let out = calc.evaluate(sys, &EvalRequest::ENERGY_GRAD_HESS).unwrap();
                (
                    out.energy.value(),
                    out.gradient_bohr.clone(),
                    out.hessian_bohr.unwrap(),
                )
            };
            let start = energy_of(&first).0;
            for other in &others {
                let here = energy_of(other);
                let alone = registry.create(name, &with(&[]), other).unwrap();
                let out = alone
                    .evaluate(other, &EvalRequest::ENERGY_GRAD_HESS)
                    .unwrap();
                let dev = (here.0 - out.energy.value()).abs();
                assert!(dev < 1e-8, "{name}: {dev:e}");
                assert!((&here.1 - &out.gradient_bohr).norm_max() < 1e-7, "{name}");
                let h = out.hessian_bohr.unwrap();
                let mut largest = 0.0_f64;
                for y in 0..h.ncols() {
                    for x in 0..h.nrows() {
                        largest = largest.max((here.2[(x, y)] - h[(x, y)]).abs());
                    }
                }
                assert!(largest < 1e-6, "{name}: {largest:e}");
            }
            assert!((energy_of(&first).0 - start).abs() < 1e-8, "{name}");
            // The same atoms again, at another structure.
            let moved = molecule(&["O", "H"], &[[0.0; 3], [0.0, 0.0, 0.99]], (0, 2));
            if name == "ugxtb" {
                assert!(energy_of(&moved).0.is_finite());
            }
        }
        // The settings that name atoms.
        for (name, extra, first) in [
            (
                "rgxtb",
                vec![("eeqbc", "fragment"), ("eeqbc_fragments", "1-2/3")],
                water(1, 0),
            ),
            ("ggxtb", vec![("spin_texture", "1:1,0,0")], water(2, 1)),
        ] {
            let calc = registry.create(name, &with(&extra), &first).unwrap();
            let e = calc
                .evaluate(&radical, &EvalRequest::ENERGY_ONLY)
                .or_else(|_| calc.evaluate(&hf, &EvalRequest::ENERGY_ONLY))
                .err()
                .unwrap()
                .to_string();
            assert!(e.contains("name atoms of the first structure"), "{e}");
        }
    }

    /// `scf_log=quiet`: an SCF that went as usual says nothing, the first Hessian and the first
    /// third derivatives one line each; `scf_log=all` says everything.
    #[test]
    fn the_run_log_is_quiet_by_default() {
        let registry = CalculatorRegistry::native();
        let sys = water(1, 0);
        let pattern = Col::from_fn(9, |i| ((3 * i + 1) as f64).cos());
        let lines = |extra: &[(&str, &str)]| {
            let calc = registry.create("rgxtb", &with(extra), &sys).unwrap();
            let mut counts = Vec::new();
            for step in 0..3 {
                calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD).unwrap();
                calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD_HESS).unwrap();
                calc.cubic_contractions(&sys, std::slice::from_ref(&pattern), &[[0, 0, 0]])
                    .unwrap();
                let notes = calc.take_notes();
                let of = |what: &str| notes.iter().filter(|n| n.contains(what)).count();
                counts.push((step, of("SCF:"), of("Hessian:"), of("third derivatives:")));
            }
            counts
        };
        assert_eq!(
            lines(&[]),
            vec![(0, 0, 1, 1), (1, 0, 0, 0), (2, 0, 0, 0)],
            "quiet"
        );
        assert_eq!(
            lines(&[("scf_log", "all")]),
            vec![(0, 2, 1, 1), (1, 2, 1, 1), (2, 2, 1, 1)],
            "all"
        );
        assert!(registry
            .create("rgxtb", &with(&[("scf_log", "some")]), &sys)
            .is_err());
    }

    #[test]
    fn an_open_shell_is_refused_by_the_restricted_reference() {
        let registry = CalculatorRegistry::native();
        // The water cation, a doublet.
        let cation = water(2, 1);
        let e = registry
            .create("rgxtb", &with(&[]), &cation)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("U: ugxtb") && e.contains("RO: rogxtb") && e.contains("G: ggxtb"));
        // gxtb chooses U for it; reference=r is refused alike.
        assert!(registry.create("gxtb", &with(&[]), &cation).is_ok());
        assert!(registry
            .create("gxtb", &with(&[("reference", "r")]), &cation)
            .is_err());
        // A structure of the run that is an open shell is refused at evaluation too.
        let calc = registry.create("rgxtb", &with(&[]), &water(1, 0)).unwrap();
        let e = calc
            .evaluate(&cation, &EvalRequest::ENERGY_GRAD)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("ugxtb"), "{e}");
        // A multiplicity the electrons cannot have.
        assert!(registry.create("ugxtb", &with(&[]), &water(2, 0)).is_err());
    }

    #[test]
    fn contradicting_and_unknown_settings_are_refused_by_the_registry() {
        let registry = CalculatorRegistry::native();
        let sys = water(1, 0);
        let e = registry
            .create("ugxtb", &with(&[("reference", "g")]), &sys)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("contradicts"), "{e}");
        let e = registry
            .create("gxtb", &with(&[("charge_limit", "4")]), &sys)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("unknown setting"), "{e}");
        assert!(registry
            .create("ggxtb", &with(&[("spin_texture", "4:1,0,0")]), &sys)
            .is_err());
        assert!(registry
            .create(
                "gxtb",
                &with(&[("eeqbc", "fragment"), ("eeqbc_fragments", "1,2/3")]),
                &sys
            )
            .is_ok());
    }

    fn h2(distance: f64) -> MolecularSystem {
        let h = Element::parse_token("H").unwrap();
        MolecularSystem::new(
            vec![h, h],
            &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [0.0, 0.0, distance]]),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }

    /// The energy of `calc` at `sys` and its notes.
    fn energy_and_notes(calc: &dyn Calculator, sys: &MolecularSystem) -> (f64, String) {
        let e = calc
            .evaluate(sys, &EvalRequest::ENERGY_ONLY)
            .unwrap()
            .energy
            .value();
        (e, calc.take_notes().join("\n"))
    }

    /// `-stability N` on stretched H2 (the Rust counterpart of `tests/test_stability.py`): with
    /// `report` the run stays R and says what it found; `off` tests within R only and says
    /// nothing; `switch` goes on with U (lower, said, kept at the next structures, which are
    /// stable and not mentioned); every `N`-th evaluation is tested; without the option
    /// nothing is.
    #[test]
    fn the_stability_options_report_and_switch_as_for_pyscf() {
        let registry = CalculatorRegistry::native();
        let options = |every: usize, external: &str| CalculatorOptions {
            stability: every,
            stability_external: external.to_string(),
            extra: with(&[("scf_log", "all")]).extra,
            ..CalculatorOptions::default()
        };
        let sys = h2(1.9);
        let plain = registry.create("gxtb", &options(0, ""), &sys).unwrap();
        assert!(!plain.evaluates_in_order());
        let (restricted, notes) = energy_and_notes(plain.as_ref(), &sys);
        assert!(!notes.contains("stability:"), "{notes}");
        for external in ["report", ""] {
            let report = registry
                .create("gxtb", &options(1, external), &sys)
                .unwrap();
            assert!(report.checks_stability() && report.evaluates_in_order());
            let (e, notes) = energy_and_notes(report.as_ref(), &sys);
            println!("report:\n{notes}");
            assert!((e - restricted).abs() < 1e-8);
            assert!(
                notes.contains(
                    "SCF stability: the R solution is unstable towards an unrestricted solution \
                     (U) (real triplet (R -> U)"
                ),
                "{notes}"
            );
            assert!(notes.contains("the kind is kept"));
            // The spin flips of a closed shell are the triplets again; no table.
            assert!(!notes.contains("spin flip") && !notes.contains("real singlet"));
        }
        let off = registry.create("gxtb", &options(1, "off"), &sys).unwrap();
        let (e, notes) = energy_and_notes(off.as_ref(), &sys);
        assert!((e - restricted).abs() < 1e-8);
        assert!(!notes.contains("SCF stability"), "{notes}");
        let switch = registry
            .create("gxtb", &options(1, "switch"), &sys)
            .unwrap();
        let (es, notes) = energy_and_notes(switch.as_ref(), &sys);
        println!("switch:\n{notes}");
        assert!(notes.contains("the run goes on with U"), "{notes}");
        assert!(es < restricted - 1e-4, "{es} {restricted}");
        assert!(switch.description().contains("switched to U"));
        // The next structures are U from the start: tested again, nothing to say.
        for distance in [1.9, 1.93, 2.2] {
            let near = h2(distance);
            let (e, notes) = energy_and_notes(switch.as_ref(), &near);
            println!("again {distance}: {e:.10}\n{notes}");
            assert!(notes.contains("g-xTB (U) SCF") && !notes.contains("SCF stability"));
            let r = registry.create("rgxtb", &options(0, ""), &near).unwrap();
            assert!(e < energy_and_notes(r.as_ref(), &near).0 - 1e-4);
            if distance == 1.9 {
                assert!((e - es).abs() < 1e-8, "{e} {es}");
            }
        }
        // The same with every structure from the EEQ-BC charges.
        let eeqbc = registry
            .create(
                "gxtb",
                &CalculatorOptions {
                    stability: 1,
                    stability_external: "switch".to_string(),
                    ..with(&[("guess", "eeqbc")])
                },
                &sys,
            )
            .unwrap();
        for _ in 0..2 {
            let (e, _) = energy_and_notes(eeqbc.as_ref(), &sys);
            assert!((e - es).abs() < 1e-7, "{e} {es}");
        }
        // Every second evaluation.
        let second = registry
            .create("gxtb", &options(2, "report"), &sys)
            .unwrap();
        let said: Vec<bool> = (0..5)
            .map(|_| {
                energy_and_notes(second.as_ref(), &sys)
                    .1
                    .contains("SCF stability")
            })
            .collect();
        assert_eq!(said, [false, true, false, true, false]);
    }

    /// The warning of charges that are not size consistent: Na+ far from water (once, with the
    /// groups), not at contact, not with fragment charges, not for a neutral system, not with the
    /// official model.
    #[test]
    fn a_charged_system_that_falls_apart_is_warned_of_once() {
        let complex = |distance: f64, cation: bool| {
            let token = |s: &str| Element::parse_token(s).unwrap();
            MolecularSystem::new(
                vec![
                    token("O"),
                    token("H"),
                    token("H"),
                    token(if cation { "Na" } else { "Ar" }),
                ],
                &positions::<Angstrom>(&[
                    [0.0, 0.0, 0.0],
                    [0.96, 0.0, 0.0],
                    [-0.24, 0.93, 0.0],
                    [0.0, -distance, 0.0],
                ]),
                SpinCharge {
                    charge: i32::from(cation),
                    multiplicity: 1,
                },
                None,
            )
            .unwrap()
        };
        let registry = CalculatorRegistry::native();
        let warnings = |extra: &[(&str, &str)], structures: &[MolecularSystem]| -> Vec<usize> {
            let calc = registry
                .create("gxtb", &with(extra), &structures[0])
                .unwrap();
            structures
                .iter()
                .map(|s| {
                    calc.evaluate(s, &EvalRequest::ENERGY_ONLY).unwrap();
                    let said = calc.take_warnings();
                    for w in &said {
                        println!("{w}");
                        assert!(
                            w.contains("falls into 2 groups")
                                && w.contains("(1-3/4)")
                                && w.contains("eeqbc_fragments=1-3/4 eeqbc_fragment_charges="),
                            "{w}"
                        );
                    }
                    said.len()
                })
                .collect()
        };
        let (near, far) = (complex(2.3, true), complex(13.0, true));
        assert_eq!(
            warnings(&[], &[near.clone(), far.clone(), far.clone()]),
            [0, 1, 0]
        );
        let charges = [
            ("eeqbc_fragments", "1-3/4"),
            ("eeqbc_fragment_charges", "0,1"),
        ];
        assert_eq!(warnings(&charges, std::slice::from_ref(&far)), [0]);
        assert_eq!(warnings(&[("eeqbc", "original")], &[far]), [0]);
        assert_eq!(warnings(&[], &[complex(13.0, false)]), [0]);
    }

    /// By default the first solution of a run is analysed with RO and G, once, and nothing with R
    /// and U; `scf_stability=off` turns it off, `first` asks for it with any reference.
    #[test]
    fn the_first_solution_of_ro_and_g_is_analysed() {
        let registry = CalculatorRegistry::native();
        let triplet = water(3, 0);
        let singlet = water(1, 0);
        for (name, extra, sys, analysed) in [
            ("rogxtb", vec![], &triplet, true),
            ("ggxtb", vec![], &triplet, true),
            ("ugxtb", vec![], &triplet, false),
            ("rgxtb", vec![], &singlet, false),
            ("rogxtb", vec![("scf_stability", "off")], &triplet, false),
            ("ggxtb", vec![("scf_stability", "off")], &triplet, false),
            ("ugxtb", vec![("scf_stability", "first")], &triplet, true),
        ] {
            let calc = registry.create(name, &with(&extra), sys).unwrap();
            let (first, notes) = energy_and_notes(calc.as_ref(), sys);
            assert_eq!(
                notes.contains("stability analysis"),
                analysed,
                "{name} {extra:?}: {notes}"
            );
            let (again, notes) = energy_and_notes(calc.as_ref(), sys);
            assert!(!notes.contains("stability analysis"), "{name}: {notes}");
            assert!((first - again).abs() < 1e-7, "{name}: {first} {again}");
        }
        // With -stability N the options decide alone.
        let every = CalculatorOptions {
            stability: 5,
            ..with(&[])
        };
        let calc = registry.create("rogxtb", &every, &triplet).unwrap();
        let (_, notes) = energy_and_notes(calc.as_ref(), &triplet);
        assert!(!notes.contains("stability analysis"), "{notes}");
    }

    /// `scf_stability=report` writes the table and changes nothing (also with
    /// `-stability_external switch`); `follow` goes on from an unstable U solution; a Fermi
    /// smearing is not tested with `-stability N` (said once) and refuses `scf_stability`.
    #[test]
    fn scf_stability_reports_or_follows_every_solution() {
        let registry = CalculatorRegistry::native();
        let create = |name: &str, extra: &[(&str, &str)], external: &str, sys: &MolecularSystem| {
            registry
                .create(
                    name,
                    &CalculatorOptions {
                        stability_external: external.to_string(),
                        ..with(extra)
                    },
                    sys,
                )
                .unwrap()
        };
        let table = create("gxtb", &[("scf_stability", "report")], "", &water(1, 0));
        let (_, notes) = energy_and_notes(table.as_ref(), &water(1, 0));
        for class in [
            "real singlet (internal)",
            "real triplet (R -> U)",
            "imaginary singlet (R -> complex R)",
            "imaginary triplet (R -> complex U)",
            "spin flip (R -> G)",
        ] {
            assert!(notes.contains(class), "{class}: {notes}");
        }
        assert!(!notes.contains("UNSTABLE") && !notes.contains("SCF stability"));
        let sys = h2(1.9);
        let r = create("rgxtb", &[], "", &sys);
        let (restricted, _) = energy_and_notes(r.as_ref(), &sys);
        let kept = create("gxtb", &[("scf_stability", "report")], "switch", &sys);
        let (e, notes) = energy_and_notes(kept.as_ref(), &sys);
        assert!((e - restricted).abs() < 1e-8 && notes.contains("UNSTABLE"));
        // U from the closed-shell start is a saddle point of U.
        let u = create("ugxtb", &[("scf_stability", "report")], "", &sys);
        let (eu, notes) = energy_and_notes(u.as_ref(), &sys);
        println!("{notes}");
        assert!((eu - restricted).abs() < 1e-8);
        assert!(notes.contains("is unstable within its kind") && notes.contains("it is kept"));
        let follow = create("ugxtb", &[("scf_stability", "follow")], "", &sys);
        let (ef, notes) = energy_and_notes(follow.as_ref(), &sys);
        println!("{notes}");
        assert!(ef < restricted - 1e-4);
        assert!(notes.contains("the SCF went on along the unstable rotation"));
        let (again, _) = energy_and_notes(follow.as_ref(), &sys);
        assert!((again - ef).abs() < 1e-8, "{again} {ef}");
        // The broken-symmetry start finds the same solution and keeps it from structure to
        // structure (the mixing of the frontier orbitals is not repeated on a broken start).
        let broken = create("ugxtb", &[("broken_symmetry", "true")], "", &sys);
        for _ in 0..3 {
            let (e, _) = energy_and_notes(broken.as_ref(), &sys);
            assert!((e - ef).abs() < 1e-7, "{e} {ef}");
        }
        let smeared = registry
            .create(
                "gxtb",
                &CalculatorOptions {
                    stability: 1,
                    ..with(&[("etemp", "300")])
                },
                &sys,
            )
            .unwrap();
        let said: Vec<bool> = (0..2)
            .map(|_| {
                energy_and_notes(smeared.as_ref(), &sys)
                    .1
                    .contains("SCF stability: not tested")
            })
            .collect();
        assert_eq!(said, [true, false]);
    }

    /// `optmain` on stretched H2 with `-stability 1`: `report` stays R and says what it found,
    /// `switch` goes on as U and says so, and the run without the option says nothing.
    #[test]
    fn optmain_reports_or_switches_on_stretched_h2() {
        use crate::cli::optmain::{config_from_cli, run};
        let dir = std::env::temp_dir().join(format!("mopt_gxtb_stability_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut first = Vec::new();
        for (name, extra) in [
            ("plain", [].as_slice()),
            ("report", ["-stability", "1"].as_slice()),
            (
                "switch",
                ["-stability", "1", "-stability_external", "switch"].as_slice(),
            ),
        ] {
            let base = dir.join(name);
            std::fs::create_dir_all(&base).unwrap();
            let xyz = base.join("h2.xyz");
            std::fs::write(&xyz, "2\nstretched\nH 0.0 0.0 0.0\nH 0.0 0.0 1.9\n").unwrap();
            let path = xyz.to_string_lossy().into_owned();
            let mut args: Vec<&str> = vec![path.as_str(), "-os", "gxtb", "-ns", "3"];
            args.extend_from_slice(extra);
            let results = run(&config_from_cli(&args).unwrap(), &base, None).unwrap();
            let log = std::fs::read_to_string(results[0].directory.join("mopt.log")).unwrap();
            let lines: Vec<&str> = log
                .lines()
                .filter(|l| l.contains("SCF stability"))
                .collect();
            println!("{name}:\n{}", lines.join("\n"));
            let profile =
                std::fs::read_to_string(results[0].directory.join("energy_profile.csv")).unwrap();
            println!("{profile}");
            match name {
                "plain" => assert!(lines.is_empty()),
                "report" => {
                    assert!(lines
                        .iter()
                        .any(|l| l.contains("the R solution is unstable towards an unrestricted")));
                    assert!(!log.contains("the run goes on with U"));
                }
                _ => {
                    assert!(lines.iter().any(|l| l.contains("the run goes on with U")));
                    assert!(log.contains("g-xTB (U) SCF"));
                    // Said once: the later U solutions are stable.
                    assert_eq!(
                        lines
                            .iter()
                            .filter(|l| l.contains("the run goes on with U"))
                            .count(),
                        1
                    );
                }
            }
            first.push(
                profile
                    .lines()
                    .filter_map(|l| l.split(',').next_back()?.trim().parse::<f64>().ok())
                    .find(|v| *v < -0.5)
                    .unwrap(),
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
        println!("first energies {first:?}");
        assert!((first[0] - first[1]).abs() < 1e-8);
        assert!(first[2] < first[0] - 1e-3);
    }
}
