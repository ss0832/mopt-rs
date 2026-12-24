//! The rate constant of an electron transfer between two separate molecules, `D + A -> D+ + A-`
//! (`etmain` with a donor and an acceptor that no bond joins): the procedure of chapter 3 of
//! A. Mutsuji's thesis and of A. Mutsuji, K. Saita, S. Maeda, RSC Adv. 2023, 13, 32097.
//!
//! 1. The equilibria of the four molecules alone (donor and acceptor, each with and without the
//!    moving electron): the initial and the final state.
//! 2. The minimum-energy crossing of the two diabatic states at every given donor-acceptor
//!    distance: of EDEEL's `V11` and `V22` of the whole pair, or ([`PairSettings::contact`] off)
//!    of the sums of the energies of the molecules alone, `E(D) + E(A)` and `E(D+) + E(A-)`,
//!    the inner spheres of two molecules that do not touch.
//! 3. The coupling there, the rate constant at every distance, and its largest value along the
//!    distance by a parabola.
//!
//! **The barrier.** Without a solvent it is `V11(SX) - E(D) - E(A)`. In a solvent
//! ([`crate::kinetics::rate::outer_sphere`]) the energies of the calculations without a solvent
//! hold the bare repulsion of the ions, and the barrier is put together from
//! `w(r) + dE_in + (lambda_out + dG_s)^2 / (4 lambda_out)`: the work of bringing the screened
//! charges together, the distortion of the two molecules at the crossing (`dE_in`, the energies
//! of the molecules alone at their structures there less those at their equilibria), and the
//! solvent. What the two molecules do to each other besides the Coulomb energy of their charges
//! is reported (`contact`), not added. The adiabatic barrier is lower by the coupling, as in the
//! paper.
//!
//! **The rate constant** is `K_A kappa Gamma (k_B T / h) exp(-dG / k_B T)` with
//! `K_A = 4 pi N_A r^2 dr` (Sutin), the transmission coefficient of Landau and Zener, the
//! tunnelling factor of Scher and Holstein, and, in a solvent of known viscosity, the diffusion
//! of the two molecules towards each other.
//!
//! **The rate constant of the paper** ([`PairRate::Edeel`]) is
//! `kappa (R T / p) (k_B T / h) exp(-dG / k_B T)` with `dG = G(SX) - G(D) - G(A) - V12`: the harmonic free
//! energies of the molecules alone at 1 atm and of the crossing without the directions across the
//! seam and between the centres, [`MOBILITY`] added to the crossing, and
//! `lambda = 2 G(SX) - G_i - G_f + 2 sqrt((G(SX) - G_i) (G(SX) - G_f))` in the transmission
//! coefficient; no tunnelling and no diffusion.
//!
//! **From the pair** ([`PairRate::Pair`], new in mopt-rs): in the gas phase the barrier of the paper is
//! mostly the repulsion of the two ions, and `V11 - E^C_{n+m+1}` mostly the attraction between the moving
//! electron and the charge of the other molecule. Here the barrier is counted from the minimum of the
//! same diabatic state at the same distance, where both cancel.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Col;

use crate::domain::{AtomId, MolecularSystem, SpinCharge, Units};
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::kinetics::rate::couplings::maximize_on_grid;
use crate::kinetics::rate::encounter::{diffusion_rate, volume_radius, EncounterPair};
use crate::kinetics::rate::inner_sphere::{
    inner_sphere, scher_holstein, InnerSphere, TunnellingFactor,
};
use crate::kinetics::rate::outer_sphere::{
    precursor_volume, solvent_barrier, transmission, Medium,
};
use crate::kinetics::rate::transfer_integral::{transfer_integral_of_spin, Carrier};
use crate::math::linalg::col_norm;
use crate::opt::state_machine::OptimizerSettings;
use crate::pes::combine::{
    edeel_states, EdeelLayout, EdeelStates, GradientProjection, PesExpr, TaskSpec,
    DEFAULT_CALCULATOR,
};
use crate::pes::constraint::{Constraint, ConstraintKind};
use crate::vib::{
    normal_modes, seam_analysis, thermochemistry, transverse_modes, Direction, SecondDirection,
    ThermoSettings,
};
use crate::workflow::driver::CalculatorSet;
use crate::workflow::electron_transfer::{
    component, evaluate, mass_weighted, optimize, with_hessian, CouplingSource,
};
use crate::workflow::Observer;

/// What the paper adds to the free energy of the pair for the restricted mobility of the molecules in
/// a solvent: -4.3 kcal/mol.
pub const MOBILITY: f64 = -4.3 * Units::KCAL_MOL_TO_HARTREE;

/// How the rate constant is put together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PairRate {
    /// The constant of the precursor complex, the electronic barrier and the tunnelling factor.
    Encounter,
    /// As in RSC Adv. 2023, 13, 32097, with free energies by these settings of the thermochemistry (`None`:
    /// with the electronic energies in their place, and without [`MOBILITY`]).
    Edeel(Option<ThermoSettings>),
    /// From the pair at the same distance: the barrier `G(SX) - G(pair)` between two structures of one
    /// diabatic state, in which the repulsion of the two charges cancels; the constant of the precursor
    /// complex with the work of `medium` (none in the gas phase); the tunnelling factor. `V11` and
    /// `V22` get the attraction between the moving electron and the charge of the other molecule,
    /// which EDEEL's states leave out.
    Pair(Option<ThermoSettings>),
}

/// The energies of [`PairRate::Edeel`] or [`PairRate::Pair`] at a crossing (Hartree); for the second the
/// pair at the distance of the crossing, at the minimum of its state, takes the place of `D` and `A`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdeelBarrier {
    /// `G(SX) - G(D) - G(A)`.
    pub nonadiabatic: f64,
    /// The reorganization energy (eqn (10) of the paper; with electronic energies for
    /// [`PairRate::Pair`]), where the crossing lies above both states. The transmission takes that of
    /// the molecules alone where it does not.
    pub reorganization: Option<f64>,
    /// `G(SX) - G(D) - G(A) - V12`.
    pub adiabatic: Option<f64>,
    /// The electronic energy of the crossing above the minimum of `V11` at the same distance, and
    /// whether that optimization converged; `None` where it failed.
    pub from_pair: Option<(f64, bool)>,
    /// Imaginary frequencies within the seam, left out.
    pub imaginary: usize,
}

/// The settings of [`run_pair_transfer`].
#[derive(Debug, Clone)]
pub struct PairSettings {
    /// Temperature (K).
    pub temperature: f64,
    /// The atoms whose centroids the donor-acceptor distance is measured between.
    pub centres: [Vec<AtomId>; 2],
    /// The donor-acceptor distances (Bohr).
    pub distances: Vec<f64>,
    /// Whether the crossings are those of the diabatic states of the whole pair (otherwise of
    /// the two molecules alone).
    pub contact: bool,
    /// The solvent (`None`: the gas phase).
    pub medium: Option<Medium>,
    /// The radii (Bohr) of the two molecules as spheres (`None`: of their van der Waals volumes,
    /// at most half the distance).
    pub radii: Option<[f64; 2]>,
    /// The optimizations of the equilibria.
    pub optimizer: OptimizerSettings,
    /// The searches of the crossings.
    pub crossing_optimizer: OptimizerSettings,
    /// The multiplicities at the crossings where they are not those of the molecules alone.
    pub crossing_states: Option<EdeelStates>,
    /// How the rate constant is put together.
    pub rate: PairRate,
}

/// One molecule in both charges.
#[derive(Debug, Clone)]
pub struct PairMolecule {
    /// Its charge and multiplicity without and with the moving electron.
    pub states: [SpinCharge; 2],
    /// Its equilibria without and with the electron.
    pub equilibria: [MolecularSystem; 2],
    /// Whether the optimizations converged.
    pub converged: [bool; 2],
    /// `energies[charge][equilibrium]` (Hartree), 0 without and 1 with the electron.
    pub energies: [[f64; 2]; 2],
}

/// What is found at one distance (Hartree, Bohr).
#[derive(Debug, Clone)]
pub struct PairCrossing {
    /// The donor-acceptor distance.
    pub distance: f64,
    /// The crossing.
    pub system: MolecularSystem,
    /// Whether its search converged.
    pub converged: bool,
    /// `V11` and `V22` there.
    pub energies: [f64; 2],
    /// The distortion energies of the donor and the acceptor in the initial state.
    pub distortion: [f64; 2],
    /// `V11` less the two molecules at the same structures and the Coulomb energy of their
    /// charges at the distance.
    pub contact: f64,
    /// The work term of the initial state (zero in the gas phase, where `V11` has it).
    pub work: f64,
    /// The outer-sphere reorganization energy.
    pub outer: f64,
    /// The part of the solvent in the barrier.
    pub solvent: f64,
    /// The barrier to the crossing.
    pub barrier: f64,
    /// The coupling, or why there is none.
    pub coupling: Result<f64, String>,
    /// The barrier less the coupling.
    pub adiabatic_barrier: Option<f64>,
    /// The energies of [`PairRate::Edeel`] and [`PairRate::Pair`].
    pub edeel: Option<EdeelBarrier>,
    /// Why the pair could not be relaxed at this distance.
    pub pair_failure: Option<String>,
    /// The rate constant (1/s) of the transfer within the pair, of [`PairRate::Pair`].
    pub first_order: Option<f64>,
    /// The mode of the inner spheres at the crossing.
    pub inner: Option<InnerSphere>,
    /// The tunnelling factor.
    pub tunnelling: Option<TunnellingFactor>,
    /// The transmission coefficient.
    pub transmission: Option<f64>,
    /// The activation-controlled rate constant (L/mol/s).
    pub rate: Option<f64>,
}

/// The result of [`run_pair_transfer`].
#[derive(Debug, Clone)]
pub struct PairResult {
    /// The donor and the acceptor.
    pub molecules: [PairMolecule; 2],
    /// `E(D+) + E(A-) - E(D) - E(A)` at the equilibria.
    pub reaction_energy: f64,
    /// The four-point reorganization energies from the initial and from the final state.
    pub four_point: [f64; 2],
    /// The radii (Bohr) used for the solvent.
    pub radii: [f64; 2],
    /// The crossings in the order of the distances.
    pub crossings: Vec<PairCrossing>,
    /// `(distance, log10 k)` of the largest activation-controlled rate constant.
    pub best: Option<(f64, f64)>,
    /// `log10` of that rate constant with the diffusion of the molecules.
    pub with_diffusion: Option<f64>,
}

/// The coupling of the orbital of the moving electron on the two molecules by the projection
/// method (`kinetics::rate::transfer_integral`): the highest occupied orbitals of the donor and
/// the acceptor with the electron, in the Fock matrix of the pair that has it on both sides, for
/// the spin of the electron that moves.
pub struct ProjectionCoupling {
    /// The fragments.
    pub layout: EdeelLayout,
    /// The states.
    pub states: EdeelStates,
    /// Orbitals within this energy (Hartree) of the highest occupied one take part.
    pub window: f64,
}

impl CouplingSource for ProjectionCoupling {
    fn name(&self) -> String {
        "projection of the orbitals of the two molecules".to_string()
    }

    fn coupling(
        &self,
        crossing: &MolecularSystem,
        _v11: f64,
        calcs: &CalculatorSet<'_>,
    ) -> MoptResult<f64> {
        let s = &self.states;
        let (d, a) = (&self.layout.donor.atoms, &self.layout.acceptor.atoms);
        let calc = calcs.get(DEFAULT_CALCULATOR)?;
        let orbitals = |sys: &MolecularSystem, what: &str| {
            calc.orbitals(sys)?.ok_or_else(|| {
                MoptError::unsupported(format!("the calculator gives no orbitals of {what}"))
            })
        };
        let mut pair = crossing.clone();
        // The unpaired electrons of the two molecules parallel.
        pair.spin_charge = SpinCharge::new(
            s.donor_with.charge + s.acceptor_with.charge,
            s.donor_with.multiplicity + s.acceptor_with.multiplicity - 1,
        );
        let whole = orbitals(&pair, "the pair")?;
        whole.require_real("the coupling by the projection method")?;
        // An alpha electron leaves when the molecule without it has fewer unpaired electrons.
        let beta = s.donor_without.multiplicity > s.donor_with.multiplicity;
        let index = |atoms: &[AtomId]| atoms.iter().map(|x| x.index()).collect::<Vec<usize>>();
        let found = transfer_integral_of_spin(
            &whole,
            &orbitals(&crossing.subsystem(d, s.donor_with)?, "the donor")?,
            &orbitals(&crossing.subsystem(a, s.acceptor_with)?, "the acceptor")?,
            &index(d),
            &index(a),
            Carrier::Hole,
            beta,
            self.window,
        )?;
        Ok(found.effective.abs())
    }
}

/// `R T / p` of an ideal gas at 1 atm (L/mol): from the standard state of 1 atm to that of 1 mol/L.
fn molar_volume(temperature: f64) -> f64 {
    Units::GAS_CONSTANT_J_MOL_K * temperature / 101_325.0 * 1000.0
}

/// The two states as sums of the energies of the molecules alone.
fn separate_states(layout: &EdeelLayout, states: &EdeelStates) -> [PesExpr; 2] {
    let part = |label: &str, atoms: &[AtomId], sc: SpinCharge| {
        (
            1.0,
            PesExpr::Task(TaskSpec::whole(label).atoms(atoms.to_vec()).spin_charge(sc)),
        )
    };
    let (d, a) = (&layout.donor.atoms, &layout.acceptor.atoms);
    [
        PesExpr::Linear(vec![
            part("donor_with", d, states.donor_with),
            part("acceptor_without", a, states.acceptor_without),
        ]),
        PesExpr::Linear(vec![
            part("donor_without", d, states.donor_without),
            part("acceptor_with", a, states.acceptor_with),
        ]),
    ]
}

/// The centroid (Bohr) of `atoms`.
fn centroid(sys: &MolecularSystem, atoms: &[AtomId]) -> [f64; 3] {
    let x = sys.coords_flat_bohr();
    let mut c = [0.0; 3];
    for a in atoms {
        for (k, value) in c.iter_mut().enumerate() {
            *value += x[3 * a.index() + k] / atoms.len() as f64;
        }
    }
    c
}

/// The distance (Bohr) of the centres of the two molecules of `sys`.
pub fn centre_distance(sys: &MolecularSystem, centres: &[Vec<AtomId>; 2]) -> f64 {
    let (a, b) = (centroid(sys, &centres[0]), centroid(sys, &centres[1]));
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// `sys` with the molecule `moved` shifted along the line of the centres to the distance `r`.
fn at_distance(
    sys: &MolecularSystem,
    centres: &[Vec<AtomId>; 2],
    moved: &[AtomId],
    r: f64,
) -> MoptResult<MolecularSystem> {
    let (a, b) = (centroid(sys, &centres[0]), centroid(sys, &centres[1]));
    let now = centre_distance(sys, centres);
    if now < 1e-6 {
        return Err(MoptError::config(
            "electron transfer: the centres of the donor and the acceptor are at one point",
        ));
    }
    let mut x = sys.coords_flat_bohr();
    for atom in moved {
        for k in 0..3 {
            x[3 * atom.index() + k] += (b[k] - a[k]) / now * (r - now);
        }
    }
    sys.with_flat_coords_bohr(&x)
}

/// The gradient of the distance of the centres: the direction along which a crossing is held.
fn centre_direction(sys: &MolecularSystem, centres: &[Vec<AtomId>; 2]) -> Col<f64> {
    let (a, b) = (centroid(sys, &centres[0]), centroid(sys, &centres[1]));
    let r = centre_distance(sys, centres).max(1e-12);
    let mut g = Col::<f64>::zeros(3 * sys.n_atoms());
    for (atoms, sign) in centres.iter().zip([-1.0, 1.0]) {
        for atom in atoms {
            for k in 0..3 {
                g[3 * atom.index() + k] += sign * (b[k] - a[k]) / (r * atoms.len() as f64);
            }
        }
    }
    g
}

/// The harmonic free energy of one molecule at its equilibrium.
fn molecule_free_energy(
    eq: &MolecularSystem,
    thermo: &ThermoSettings,
    calcs: &CalculatorSet<'_>,
) -> MoptResult<f64> {
    let mut expr = PesExpr::Task(TaskSpec::whole("molecule"));
    let (e, _, h) = with_hessian(&mut expr, eq, calcs)?;
    let modes = normal_modes(eq, &h, true)?;
    Ok(thermochemistry(eq, &modes, e, thermo)?.gibbs.total)
}

/// The harmonic free energy of the crossing `sx` of `states`, whose vibrations are orthogonal to the
/// difference gradient and to the line of the centres, and the number of its imaginary frequencies.
fn held_crossing_free_energy(
    [mut v11, mut v22]: [PesExpr; 2],
    sx: &MolecularSystem,
    centres: &[Vec<AtomId>; 2],
    thermo: &ThermoSettings,
    calcs: &CalculatorSet<'_>,
) -> MoptResult<(f64, usize)> {
    let (e1, g1, h1) = with_hessian(&mut v11, sx, calcs).context("V11 with its Hessian")?;
    let (e2, g2, h2) = with_hessian(&mut v22, sx, calcs).context("V22 with its Hessian")?;
    let difference = &g1 - &g2;
    let length = col_norm(&difference);
    let across = Col::from_fn(difference.nrows(), |i| difference[i] / length);
    let seam = seam_analysis(
        sx,
        [e1, e2],
        [&g1, &g2],
        [&h1, &h2],
        std::slice::from_ref(&across),
        SecondDirection::FromHessians,
        true,
    )?;
    let removed = [
        Direction::Gradient(across),
        Direction::Gradient(centre_direction(sx, centres)),
    ];
    let modes = transverse_modes(sx, &seam.hessian, true, &removed)?;
    let th = thermochemistry(sx, &modes, e1, thermo)?;
    Ok((th.gibbs.total, th.imaginary))
}

/// The harmonic free energy of the minimum `sys` of the state `expr` at a given distance of the
/// centres, whose vibrations are orthogonal to the line between them and to `across`, the direction
/// of the transfer, as those of the crossing are.
fn held_minimum_free_energy(
    mut expr: PesExpr,
    sys: &MolecularSystem,
    centres: &[Vec<AtomId>; 2],
    across: Col<f64>,
    thermo: &ThermoSettings,
    calcs: &CalculatorSet<'_>,
) -> MoptResult<f64> {
    let (e, _, h) =
        with_hessian(&mut expr, sys, calcs).context("a state of the pair with its Hessian")?;
    let removed = [
        Direction::Gradient(across),
        Direction::Gradient(centre_direction(sys, centres)),
    ];
    let modes = transverse_modes(sys, &h, true, &removed)?;
    Ok(thermochemistry(sys, &modes, e, thermo)?.gibbs.total)
}

/// One molecule of the pair in both charges.
fn molecule(
    pair: &MolecularSystem,
    atoms: &[AtomId],
    states: [SpinCharge; 2],
    name: &str,
    settings: &OptimizerSettings,
    calcs: &CalculatorSet<'_>,
    observers: &mut [&mut dyn Observer],
) -> MoptResult<PairMolecule> {
    let mut found = Vec::with_capacity(2);
    let mut converged = [false; 2];
    for (k, sc) in states.iter().enumerate() {
        let (eq, ok) = optimize(
            PesExpr::Task(TaskSpec::whole("molecule")),
            &pair.subsystem(atoms, *sc)?,
            settings,
            calcs,
            observers,
        )
        .context(format!(
            "the equilibrium of the {name} {} the moving electron",
            ["without", "with"][k]
        ))?;
        converged[k] = ok;
        found.push(eq);
    }
    let mut energies = [[0.0; 2]; 2];
    for (i, sc) in states.iter().enumerate() {
        for (j, eq) in found.iter().enumerate() {
            let mut sys = eq.clone();
            sys.spin_charge = *sc;
            let mut expr = PesExpr::Task(TaskSpec::whole("molecule"));
            energies[i][j] = evaluate(&mut expr, &sys, calcs)?.total.energy.value();
        }
    }
    Ok(PairMolecule {
        states,
        equilibria: [found[0].clone(), found[1].clone()],
        converged,
        energies,
    })
}

/// Run the procedure from `start`, the pair with the moving electron.
#[allow(clippy::too_many_arguments)]
pub fn run_pair_transfer(
    layout: &EdeelLayout,
    states: &EdeelStates,
    coupling: &dyn CouplingSource,
    start: &MolecularSystem,
    settings: &PairSettings,
    calcs: &CalculatorSet<'_>,
    observers: &mut [&mut dyn Observer],
) -> MoptResult<PairResult> {
    let (d_atoms, a_atoms) = (&layout.donor.atoms, &layout.acceptor.atoms);
    if d_atoms.len() + a_atoms.len() != start.n_atoms() {
        return Err(MoptError::config(format!(
            "electron transfer between two molecules: the donor and the acceptor have {} of the \
             {} atoms (every atom belongs to one of them)",
            d_atoms.len() + a_atoms.len(),
            start.n_atoms()
        )));
    }
    let bad = |r: &f64| r.is_nan() || *r <= 0.0;
    if settings.distances.is_empty() || settings.distances.iter().any(bad) {
        return Err(MoptError::config(
            "electron transfer: the donor-acceptor distances must be positive",
        ));
    }
    let kt = Units::BOLTZMANN_HARTREE_PER_K * settings.temperature;
    let frequency = Units::BOLTZMANN_J_PER_K * settings.temperature / Units::PLANCK_J_S;
    let donor = molecule(
        start,
        d_atoms,
        [states.donor_without, states.donor_with],
        "donor",
        &settings.optimizer,
        calcs,
        observers,
    )?;
    let acceptor = molecule(
        start,
        a_atoms,
        [states.acceptor_without, states.acceptor_with],
        "acceptor",
        &settings.optimizer,
        calcs,
        observers,
    )?;
    let (ed, ea) = (donor.energies, acceptor.energies);
    // Donor with, acceptor without at their equilibria; the final state the other way round.
    let (e_donor, e_acceptor) = (ed[1][1], ea[0][0]);
    let initial = e_donor + e_acceptor;
    let reaction_energy = ed[0][0] + ea[1][1] - initial;
    let four_point = [
        (ed[0][1] - ed[0][0]) + (ea[1][0] - ea[1][1]),
        (ed[1][0] - ed[1][1]) + (ea[0][1] - ea[0][0]),
    ];
    // One radius per molecule, the mean of its two charges: the solvation changes with the
    // charge alone, and cancels in a self-exchange.
    let own_radii = [&donor, &acceptor]
        .map(|m| 0.5 * (volume_radius(&m.equilibria[0]) + volume_radius(&m.equilibria[1])));
    // The free energies of the initial and the final state: the molecules alone, at 1 atm.
    let ends = match settings.rate {
        PairRate::Encounter | PairRate::Pair(_) => None,
        PairRate::Edeel(None) => Some([initial, ed[0][0] + ea[1][1]]),
        PairRate::Edeel(Some(t)) => {
            let g = |m: &PairMolecule, k: usize| {
                molecule_free_energy(&m.equilibria[k], &t, calcs)
                    .context("the free energy of a molecule alone")
            };
            Some([
                g(&donor, 1)? + g(&acceptor, 0)?,
                g(&donor, 0)? + g(&acceptor, 1)?,
            ])
        }
    };
    let at_crossing = settings.crossing_states.as_ref().unwrap_or(states);
    let charge = |sc: SpinCharge| f64::from(sc.charge);
    let z_initial = [charge(states.donor_with), charge(states.acceptor_without)];
    let z_final = [charge(states.donor_without), charge(states.acceptor_with)];
    // EDEEL's V11 has the repulsion of the pair without the moving electron.
    let z_bare = if matches!(settings.rate, PairRate::Pair(_)) {
        z_initial[0] * z_initial[1]
    } else {
        charge(states.donor_without) * charge(states.acceptor_without)
    };

    let surfaces = |r: f64| -> MoptResult<[PesExpr; 2]> {
        if let PairRate::Pair(_) = settings.rate {
            let missing = [states.acceptor_without, states.donor_without].map(|s| -charge(s) / r);
            edeel_states(&layout.clone().shifted(missing), at_crossing)
        } else if settings.contact {
            edeel_states(layout, at_crossing)
        } else {
            Ok(separate_states(layout, at_crossing))
        }
    };
    let mut crossings: Vec<PairCrossing> = Vec::with_capacity(settings.distances.len());
    // The start: the molecules between their two equilibria do not exist as one structure, so
    // the search starts from the structure given.
    let mut from = start.clone();
    let mut radii = settings.radii.unwrap_or(own_radii);
    // The relaxed pair of the distance before, in the initial and in the final state.
    let mut relaxed: [Option<MolecularSystem>; 2] = [None, None];
    for &r in &settings.distances {
        let placed = at_distance(&from, &settings.centres, a_atoms, r)?;
        let (sx, converged) = if settings.contact || crossings.is_empty() {
            let mut opt = settings.crossing_optimizer.clone();
            opt.constraints.push(Constraint::with_target(
                ConstraintKind::Distance(settings.centres[0].clone(), settings.centres[1].clone()),
                r,
            ));
            let [v11, v22] = surfaces(r)?;
            optimize(
                PesExpr::combine(
                    Box::new(GradientProjection::mesx()),
                    vec!["V11".to_string(), "V22".to_string()],
                    vec![v11, v22],
                )?,
                &placed,
                &opt,
                calcs,
                observers,
            )
            .context(format!(
                "the crossing at the distance {:.2} Angstrom",
                r * Units::BOHR_TO_ANGSTROM
            ))?
        } else {
            // Molecules that do not see each other: the same crossing at another distance.
            let same = crossings.last().is_some_and(|c| c.converged);
            (placed, same)
        };
        from = sx.clone();
        let [mut v11, mut v22] = surfaces(r)?;
        let e1 = evaluate(&mut v11, &sx, calcs).context("V11")?;
        let e2 = evaluate(&mut v22, &sx, calcs).context("V22")?;
        let (v1, v2) = (e1.total.energy.value(), e2.total.energy.value());
        let at_donor = component(&e1, "donor_with")?;
        let at_acceptor =
            component(&e2, "acceptor_without").or_else(|_| component(&e1, "acceptor_without"))?;
        let distortion = [at_donor - e_donor, at_acceptor - e_acceptor];
        let contact = if settings.contact {
            v1 - at_donor - at_acceptor - z_bare / r
        } else {
            0.0
        };
        let inside = distortion[0] + distortion[1];
        let (work, outer, solvent, barrier) = match &settings.medium {
            None => (0.0, 0.0, 0.0, v1 - initial),
            Some(m) => {
                let a = settings.radii.unwrap_or(own_radii.map(|x| x.min(0.5 * r)));
                radii = a;
                let w = m.work(z_initial, r, settings.temperature);
                let outer = m.reorganization(a, r);
                let shift = m.work(z_final, r, settings.temperature) - w
                    + m.solvation_change(a[0], z_initial[0], z_final[0])
                    + m.solvation_change(a[1], z_initial[1], z_final[1]);
                let solvent = solvent_barrier(outer, shift);
                (w, outer, solvent, w + inside + solvent)
            }
        };
        let inner = (inside > 1e-8)
            .then(|| {
                inner_sphere(
                    &mass_weighted(&sx, &e1.total.gradient_bohr),
                    &mass_weighted(&sx, &e2.total.gradient_bohr),
                    inside,
                )
                .ok()
            })
            .flatten();
        let tunnelling = inner
            .filter(|p| p.reorganization > 0.0)
            .and_then(|p| scher_holstein(p.quantum, p.reaction_energy, p.reorganization, kt).ok());
        let v12 = coupling
            .coupling(&sx, v1, calcs)
            .map(f64::abs)
            .map_err(|e| e.to_string());
        let lambda = inner.map_or(four_point[0], |p| p.reorganization) + outer;
        let kappa = v12.as_ref().ok().map(|&v| transmission(v, lambda, kt));
        // The coupling cannot lower the barrier below the work and the reaction energy.
        let adiabatic_barrier = v12
            .as_ref()
            .ok()
            .map(|&v| (barrier - v).max(barrier.min(work.max(work + reaction_energy))));
        let encounter = kappa.zip(adiabatic_barrier).map(|(kappa, g)| {
            let ln_gamma = tunnelling.map_or(0.0, |t| t.ln_gamma);
            precursor_volume(r) * kappa * frequency * (ln_gamma - g / kt).exp()
        });
        let held = |expr: PesExpr, from: &MolecularSystem, observers: &mut [&mut dyn Observer]| {
            let mut opt = settings.optimizer.clone();
            opt.constraints.push(Constraint::with_target(
                ConstraintKind::Distance(settings.centres[0].clone(), settings.centres[1].clone()),
                r,
            ));
            optimize(expr, from, &opt, calcs, observers)
                .context("the minimum of a state at the distance of the crossing")
        };
        let mut pair_failure = None;
        let edeel = match settings.rate {
            PairRate::Encounter => None,
            PairRate::Edeel(thermo) | PairRate::Pair(thermo) => {
                // Between two structures of the pair a small imaginary frequency of one of them
                // counts as a small real one, or the numbers of vibrations differ.
                let thermo = thermo.map(|t| match &ends {
                    None => ThermoSettings {
                        invert_below: t.invert_below.or(Some(t.cutoff)),
                        ..t
                    },
                    Some(_) => t,
                });
                let (g, imaginary) = match &thermo {
                    Some(t) => {
                        held_crossing_free_energy(surfaces(r)?, &sx, &settings.centres, t, calcs)?
                    }
                    None => (v1, 0),
                };
                // A diabatic state can have no minimum at a distance (two ions that would bind).
                let mut end = |second: bool| -> MoptResult<(f64, f64, bool)> {
                    let pick = |[a, b]: [PesExpr; 2]| if second { b } else { a };
                    let energy = |sys: &MolecularSystem| -> MoptResult<f64> {
                        let e = evaluate(&mut pick(surfaces(r)?), sys, calcs)?;
                        Ok(e.total.energy.value())
                    };
                    // From the relaxed pair of the distance before where that lies lower than
                    // the crossing: only the distance has changed.
                    let before = &mut relaxed[usize::from(second)];
                    let mut from = sx.clone();
                    if let Some(sys) = before.take() {
                        let sys = at_distance(&sys, &settings.centres, a_atoms, r)?;
                        if energy(&sys).is_ok_and(|e| e < if second { v2 } else { v1 }) {
                            from = sys;
                        }
                    }
                    let (sys, ok) = held(pick(surfaces(r)?), &from, observers)?;
                    let e = energy(&sys)?;
                    *before = ok.then(|| sys.clone());
                    let free = match (&ends, &thermo) {
                        (None, Some(t)) => held_minimum_free_energy(
                            pick(surfaces(r)?),
                            &sys,
                            &settings.centres,
                            &e1.total.gradient_bohr - &e2.total.gradient_bohr,
                            t,
                            calcs,
                        )?,
                        _ => e,
                    };
                    Ok((e, free, ok))
                };
                let first = end(false);
                let from_pair = first.as_ref().ok().map(|&(e, _, ok)| (v1 - e, ok));
                // The crossing above the initial and above the final state.
                let lambda = |up: f64, down: f64| {
                    (up > 0.0 && down > 0.0).then(|| up + down + 2.0 * (up * down).sqrt())
                };
                let heights = match &ends {
                    Some([gi, gf]) => {
                        if let Err(e) = &first {
                            pair_failure = Some(e.to_string());
                        }
                        let mobility = thermo.map_or(0.0, |_| MOBILITY);
                        let (up, down) = (g + mobility - gi, g + mobility - gf);
                        Some((up, down, lambda(up, down)))
                    }
                    None => match first.and_then(|a| Ok((a, end(true)?))) {
                        // Its lambda is that of the electronic energies: the changes of the
                        // vibrations at the side of the transfer are no part of the parabolas.
                        Ok(((ei, gi, _), (ef, gf, _))) => {
                            Some((g - gi, g - gf, lambda(v1 - ei, v1 - ef)))
                        }
                        Err(e) => {
                            pair_failure = Some(e.to_string());
                            None
                        }
                    },
                };
                heights.map(|(up, _, reorganization)| EdeelBarrier {
                    nonadiabatic: up,
                    reorganization,
                    adiabatic: v12.as_ref().ok().map(|&v| up - v),
                    from_pair,
                    imaginary,
                })
            }
        };
        let mut first_order = None;
        // Where the crossing lies below a state there is no lambda of the two heights.
        let alone = four_point[0];
        let (kappa, rate) = match (&edeel, settings.rate) {
            (Some(e), PairRate::Edeel(_)) => {
                let kappa = v12
                    .as_ref()
                    .ok()
                    .map(|&v| transmission(v, e.reorganization.unwrap_or(alone), kt));
                let rate = kappa.zip(e.adiabatic).map(|(kappa, g)| {
                    kappa * molar_volume(settings.temperature) * frequency * (-g / kt).exp()
                });
                (kappa, rate)
            }
            (Some(e), _) => {
                let kappa = v12
                    .as_ref()
                    .ok()
                    .map(|&v| transmission(v, e.reorganization.unwrap_or(alone) + outer, kt));
                let ln_gamma = tunnelling.map_or(0.0, |t| t.ln_gamma);
                first_order = kappa.zip(e.adiabatic).map(|(kappa, g)| {
                    // The coupling cannot take away more than the barrier.
                    kappa * frequency * (ln_gamma - (g + solvent).max(0.0) / kt).exp()
                });
                let rate = first_order.map(|k| precursor_volume(r) * k * (-work / kt).exp());
                (kappa, rate)
            }
            (None, PairRate::Encounter) => (kappa, encounter),
            (None, _) => (kappa, None),
        };
        crossings.push(PairCrossing {
            distance: r,
            system: sx,
            converged,
            energies: [v1, v2],
            distortion,
            contact,
            work,
            outer,
            solvent,
            barrier,
            coupling: v12,
            adiabatic_barrier,
            edeel,
            pair_failure,
            first_order,
            inner,
            tunnelling,
            transmission: kappa,
            rate,
        });
    }
    let mut points: Vec<(f64, f64)> = crossings
        .iter()
        .filter_map(|c| Some((c.distance, c.rate?.log10())))
        .collect();
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    let best = maximize_on_grid(&points);
    let with_diffusion =
        settings
            .medium
            .and_then(|m| m.viscosity)
            .zip(best)
            .map(|(viscosity, (_, k))| {
                let pair = EncounterPair::of(&donor.equilibria[1], &acceptor.equilibria[0]);
                let limit = diffusion_rate(&pair, settings.temperature, viscosity);
                let k = 10f64.powf(k);
                (k * limit / (k + limit)).log10()
            });
    Ok(PairResult {
        molecules: [donor, acceptor],
        reaction_energy,
        four_point,
        radii,
        crossings,
        best,
        with_diffusion,
    })
}
