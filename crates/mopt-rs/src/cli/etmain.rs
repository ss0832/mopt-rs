//! `etmain`: the rate constant of an electron transfer from one structure
//! ([`crate::workflow::electron_transfer`], `docs/source/electron_transfer.md`).
//!
//! The structure is the system with the moving electron on the donor. The fragments are
//! built from `-et_donor` and `-et_acceptor`: separate molecules when no bond joins them,
//! otherwise a molecule of donor, bridge, and acceptor (the other atoms, or `-et_bridge`),
//! whose donor-bridge and bridge-acceptor fragments have the bonds they cut capped by
//! hydrogens. `-et_charges` are the charges of the two fragments without the moving electron;
//! the multiplicities are the lowest ones unless `-et_mult` gives them. The optimizer settings
//! and the calculator are those of `optmain`.
//!
//! The barriers: `dE` of the electronic energies with the solvent shift (the thesis) and, by
//! default (`-et_free_energy off` leaves it out), the free energy of activation `dG` from the
//! harmonic thermal corrections at the initial equilibrium and within the seam at each
//! crossing (`-press`, `-freq_corr`, and the other settings of the thermochemistry of
//! `optmain`; the temperature is `-et_temperature`). The rate constants are given with both,
//! and with each the apparent free energy of activation that the Eyring equation gives it.
//!
//! The run writes `mopt.log`, `et_scan.csv` (one row per crossing), `et_summary.json`, the
//! equilibria `eq_initial.xyz` and `eq_final.xyz`, and the crossings `crossings.xyz`.
//!
//! `-et_method hopping` is the hop of a charge (`-et_carrier hole` or `electron`) between two
//! molecules instead ([`crate::workflow::hopping`]): `-et_donor` is the molecule it starts on,
//! `-et_acceptor` the other, `-et_charges` their charges without the carrier, and the
//! structure is the pair in those charges. The transfer integral of the projection method at
//! that structure, the four-point reorganization energy from the equilibria of both molecules
//! in both charges, and the Marcus rates both ways; the run writes `mopt.log`,
//! `hop_summary.json`, and the equilibria `molecule_{a,b}_{without,with}.xyz`.
//!
//! A donor and an acceptor that no bond joins are two separate molecules
//! ([`crate::workflow::electron_transfer_pair`]): the crossings at the donor-acceptor distances
//! `-et_distance` between `-et_centers` and the bimolecular rate constant, by the procedure of
//! the paper of EDEEL (`-et_rate edeel`, the default) or from the constant of the precursor
//! complex, in the gas phase or in `-et_medium` (`-et_rate encounter`); the run writes `et_pair.csv` (one row per distance),
//! `et_pair.json`, `crossings.xyz`, and `{donor,acceptor}_{without,with}.xyz`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::path::{Path, PathBuf};

use super::optmain::OptmainConfig;
use crate::core_infra::arg_parser::{parse_atom_indices_one_based, ParsedArgs};
use crate::core_infra::clock::DateTime;
use crate::core_infra::log::{Level, Logger};
use crate::domain::{AtomId, MolecularSystem, Quantity, SpinCharge, Units};
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::io::xyz::{format_xyz_system, read_xyz_file};
use crate::kinetics::rate::outer_sphere::Medium;
use crate::kinetics::rate::transfer_integral::Carrier;
use crate::pes::combine::{EdeelLayout, EdeelStates};
use crate::pes::oniom::layout::LinkPlacement;
use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};
use crate::vib::{QuasiHarmonic, ThermoSettings};
use crate::workflow::driver::CalculatorSet;
use crate::workflow::electron_transfer::{
    apparent_barrier, run_transfer, AutoCoupling, CouplingSource, CrossingResult, CrossingSearch,
    EdeelCoupling, ExcitedStateCoupling, ExcitedStateFormula, GivenCoupling, MullikenHushCoupling,
    TransferResult, TransferSettings,
};
use crate::workflow::electron_transfer_pair::{
    centre_distance, run_pair_transfer, PairRate, PairResult, PairSettings, ProjectionCoupling,
};
use crate::workflow::hopping::{run_hopping, HoppingResult, HoppingSettings};
use crate::workflow::journal::RunJournal;
use crate::workflow::narrated::Narrated;
use crate::workflow::observers::{ProgressLog, RunFiles, StopFile};
use crate::workflow::Observer;

/// What `etmain` computes (`-et_method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EtMethod {
    /// The transfer within a molecule of donor, bridge, and acceptor by EDEEL.
    Edeel,
    /// The hop of a charge between two molecules.
    Hopping,
}

impl EtMethod {
    /// `edeel` or `hopping`.
    pub fn parse(text: &str) -> MoptResult<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "edeel" => Ok(Self::Edeel),
            "hopping" | "hop" => Ok(Self::Hopping),
            other => Err(MoptError::parse(format!(
                "-et_method is edeel or hopping, got '{other}'"
            ))),
        }
    }
}

/// Where the coupling comes from (`-et_coupling`).
#[derive(Debug, Clone, PartialEq)]
pub enum CouplingChoice {
    /// Mulliken-Hush when the calculator gives transitions, else EDEEL's.
    Auto,
    /// EDEEL's adiabatic coupling.
    Edeel,
    /// Mulliken-Hush.
    MullikenHush,
    /// Generalized Mulliken-Hush.
    GeneralizedMullikenHush,
    /// Fragment charge difference.
    FragmentChargeDifference,
    /// The orbitals of the moving electron on two separate molecules, projected on the pair.
    Projection,
    /// A given value (Hartree).
    Given(f64),
}

/// The settings of `etmain`.
#[derive(Debug, Clone)]
pub struct EtmainConfig {
    /// The optmain settings (calculator, state, optimizer).
    pub base: OptmainConfig,
    /// `-et_method`.
    pub method: EtMethod,
    /// `-et_carrier` (of `-et_method hopping`).
    pub carrier: Carrier,
    /// The donor atoms.
    pub donor: Vec<AtomId>,
    /// The acceptor atoms.
    pub acceptor: Vec<AtomId>,
    /// `None`: found (`auto`); `Some(empty)`: separate molecules; else the bridge atoms.
    pub bridge: Option<Vec<AtomId>>,
    /// The charges of the donor and acceptor fragments without the moving electron.
    pub charges: [i32; 2],
    /// The five multiplicities, when given (`-et_method edeel`).
    pub multiplicities: Option<[u32; 5]>,
    /// The four multiplicities of the two molecules without and with the carrier, when given
    /// (`-et_method hopping`).
    pub hopping_multiplicities: Option<[u32; 4]>,
    /// The solvent reorganization energies (Hartree).
    pub solvent: Option<[f64; 2]>,
    /// `alpha_SA` of the scan.
    pub alphas: Vec<f64>,
    /// The coupling.
    pub coupling: CouplingChoice,
    /// Temperature (K).
    pub temperature: f64,
    /// The start of the final state.
    pub final_start: Option<PathBuf>,
    /// Excited states searched for the charge-transfer state.
    pub states: usize,
    /// `-et_free_energy`: the free energies of activation (Hessians at the initial
    /// equilibrium and at the crossings).
    pub free_energy: bool,
    /// Whether `-et_free_energy` was given.
    pub free_energy_given: bool,
    /// The settings of their thermochemistry.
    pub thermo: ThermoSettings,
    /// Whether `-freq_corr` was given.
    pub frequency_correction_given: bool,
    /// `-et_crossing`: how the crossings are searched.
    pub crossing_search: CrossingSearch,
    /// What two separate molecules take besides.
    pub pair: PairOptions,
}

/// The rate constant of two separate molecules (`-et_rate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateChoice {
    /// That of the paper of EDEEL.
    Edeel,
    /// With the barrier from the pair at the same distance.
    Pair,
    /// With the electronic barrier from the molecules alone.
    Encounter,
}

/// The options of an electron transfer between two separate molecules.
#[derive(Debug, Clone)]
pub struct PairOptions {
    /// `-et_distance` (Bohr).
    pub distances: Vec<f64>,
    /// `-et_centers`.
    pub centres: Option<[Vec<AtomId>; 2]>,
    /// `-et_medium` with `-et_ionic`.
    pub medium: Option<Medium>,
    /// `-et_radii` (Bohr).
    pub radii: Option<[f64; 2]>,
    /// `-et_contact`.
    pub contact: bool,
    /// `-et_rate`.
    pub rate: RateChoice,
    /// `-et_mult_crossing`.
    pub crossing_multiplicities: Option<[u32; 5]>,
}

impl PairOptions {
    /// Refuses a solvent of the calculator together with another model of it, or with a term in
    /// vacuum.
    fn goes_with(&self, options: &CalculatorOptions) -> MoptResult<()> {
        let Some((kind, solvent)) = &options.solvation else {
            return Ok(());
        };
        if self.medium.is_some() {
            return Err(MoptError::config(format!(
                "-et_medium and -{kind} {solvent} would count the solvent twice: give one of them"
            )));
        }
        if self.rate == RateChoice::Pair {
            return Err(MoptError::config(format!(
                "-et_rate pair has the attraction between the moving electron and the charge of the other \
                 molecule as that of two points in vacuum, which does not go with -{kind} {solvent}: \
                 take -et_rate edeel (the default) with it, or -et_rate pair with -et_medium"
            )));
        }
        Ok(())
    }

    fn from_args(p: &ParsedArgs) -> MoptResult<Self> {
        let lengths = |name: &str| -> MoptResult<Vec<f64>> {
            p.get_list(name)
                .iter()
                .map(|t| match t.parse::<f64>() {
                    Ok(v) if v.is_finite() && v > 0.0 => Ok(v * Units::ANGSTROM_TO_BOHR),
                    _ => Err(MoptError::parse(format!(
                        "-{name}: positive numbers (Angstrom), got '{t}'"
                    ))),
                })
                .collect()
        };
        let centres = match p.get_list("et_centers") {
            [] => None,
            [d, a] => Some([atoms(d, "-et_centers")?, atoms(a, "-et_centers")?]),
            _ => {
                return Err(MoptError::parse(
                    "-et_centers takes the atoms of the donor and those of the acceptor",
                ))
            }
        };
        let ionic = p.get_f64("et_ionic", 0.0)?;
        if !(ionic.is_finite() && ionic >= 0.0) {
            return Err(MoptError::parse("-et_ionic: an ionic strength (mol/L)"));
        }
        let medium = match p.get_str("et_medium", "gas").trim() {
            "gas" => None,
            text => Some(Medium {
                ionic_strength: ionic,
                ..Medium::parse(text)?
            }),
        };
        let radii = match lengths("et_radii")?[..] {
            [] => None,
            [d, a] => Some([d, a]),
            _ => return Err(MoptError::parse("-et_radii takes two radii (Angstrom)")),
        };
        let rate = match p.get_str("et_rate", "edeel").trim() {
            "edeel" => RateChoice::Edeel,
            "pair" => RateChoice::Pair,
            "encounter" => RateChoice::Encounter,
            other => {
                return Err(MoptError::parse(format!(
                    "-et_rate is edeel, pair, or encounter, got '{other}'"
                )))
            }
        };
        let multiplicities: Vec<u32> = p
            .get_list("et_mult_crossing")
            .iter()
            .map(|t| {
                t.parse::<u32>()
                    .ok()
                    .filter(|&m| m > 0)
                    .ok_or_else(|| MoptError::parse("-et_mult_crossing: positive integers"))
            })
            .collect::<MoptResult<_>>()?;
        let crossing_multiplicities = match multiplicities[..] {
            [] => None,
            [a, b, c, d, e] => Some([a, b, c, d, e]),
            _ => {
                return Err(MoptError::parse(
                    "-et_mult_crossing takes five multiplicities, in the order of -et_mult",
                ))
            }
        };
        Ok(Self {
            distances: lengths("et_distance")?,
            rate,
            crossing_multiplicities,
            centres,
            medium,
            radii,
            contact: match p.get_str("et_contact", "on").trim() {
                "on" => true,
                "off" => false,
                other => {
                    return Err(MoptError::parse(format!(
                        "-et_contact is on or off, got '{other}'"
                    )))
                }
            },
        })
    }

    /// The centres of the two molecules: those given, the metal atom of a molecule that has
    /// one, or all its atoms.
    fn centres_of(&self, sys: &MolecularSystem, layout: &EdeelLayout) -> [Vec<AtomId>; 2] {
        if let Some(c) = &self.centres {
            return c.clone();
        }
        [&layout.donor.atoms, &layout.acceptor.atoms].map(|atoms| {
            let metals: Vec<AtomId> = atoms
                .iter()
                .copied()
                .filter(|a| {
                    matches!(
                        sys.element(*a).atomic_number(),
                        21..=30 | 39..=48 | 57..=80 | 89..=112
                    )
                })
                .collect();
            if metals.len() == 1 {
                metals
            } else {
                atoms.clone()
            }
        })
    }
}

fn atoms(text: &str, what: &str) -> MoptResult<Vec<AtomId>> {
    parse_atom_indices_one_based(text)
        .map_err(|e| MoptError::parse(format!("{what}: {e}")))?
        .into_iter()
        .map(AtomId::from_one_based)
        .collect()
}

fn alphas(text: &str) -> MoptResult<Vec<f64>> {
    let parts: Vec<f64> = text
        .split(',')
        .map(|t| {
            t.trim()
                .parse::<f64>()
                .map_err(|_| MoptError::parse(format!("-et_alpha: '{t}' is not a number")))
        })
        .collect::<MoptResult<_>>()?;
    let [start, end, step] = parts[..] else {
        return Err(MoptError::parse("-et_alpha takes START,END,STEP"));
    };
    if !(step.is_finite() && step > 0.0) {
        return Err(MoptError::parse("-et_alpha: the step must be positive"));
    }
    let steps = (start - end).abs() / step;
    if steps.is_nan() || steps > 1e5 {
        return Err(MoptError::parse("-et_alpha: more than 100000 values"));
    }
    let n = ((start - end).abs() / step + 1e-9).floor() as usize;
    let sign = if end < start { -1.0 } else { 1.0 };
    Ok((0..=n).map(|k| start + sign * step * k as f64).collect())
}

impl EtmainConfig {
    /// The settings of the command line `p`.
    pub fn from_args(p: &ParsedArgs) -> MoptResult<Self> {
        let base = OptmainConfig::from_args(p)?;
        let donor = atoms(
            p.get_opt_str("et_donor")
                .ok_or_else(|| MoptError::config("etmain needs -et_donor"))?,
            "-et_donor",
        )?;
        let acceptor = atoms(
            p.get_opt_str("et_acceptor")
                .ok_or_else(|| MoptError::config("etmain needs -et_acceptor"))?,
            "-et_acceptor",
        )?;
        let bridge = match p.get_str("et_bridge", "auto").trim() {
            "auto" => None,
            "none" => Some(Vec::new()),
            list => Some(atoms(list, "-et_bridge")?),
        };
        let charges = p.get_list("et_charges");
        let charges = match charges {
            [] => [0, 0],
            [a, b] => [
                a.parse()
                    .map_err(|_| MoptError::parse("-et_charges: integers"))?,
                b.parse()
                    .map_err(|_| MoptError::parse("-et_charges: integers"))?,
            ],
            _ => return Err(MoptError::parse("-et_charges takes two charges")),
        };
        let method = EtMethod::parse(p.get_str("et_method", "edeel"))?;
        let given: Vec<u32> = p
            .get_list("et_mult")
            .iter()
            .map(|t| {
                t.parse::<u32>()
                    .ok()
                    .filter(|&m| m > 0)
                    .ok_or_else(|| MoptError::parse("-et_mult: positive integers"))
            })
            .collect::<MoptResult<_>>()?;
        let (multiplicities, hopping_multiplicities) = match (method, &given[..]) {
            (_, []) => (None, None),
            (EtMethod::Edeel, &[a, b, c, d, e]) => (Some([a, b, c, d, e]), None),
            (EtMethod::Hopping, &[a, b, c, d]) => (None, Some([a, b, c, d])),
            (EtMethod::Edeel, _) => {
                return Err(MoptError::parse("-et_mult takes five multiplicities"))
            }
            (EtMethod::Hopping, _) => {
                return Err(MoptError::parse(
                    "-et_mult takes four multiplicities with -et_method hopping",
                ))
            }
        };
        let solvent = match p.get_list("et_lambda_s") {
            [] => None,
            [a, b] => {
                let ev = |t: &String| -> MoptResult<f64> {
                    t.parse::<f64>()
                        .map(|v| v * Units::EV_TO_HARTREE)
                        .map_err(|_| MoptError::parse("-et_lambda_s: numbers (eV)"))
                };
                Some([ev(a)?, ev(b)?])
            }
            _ => return Err(MoptError::parse("-et_lambda_s takes two energies (eV)")),
        };
        let coupling = match p
            .get_str("et_coupling", "auto")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "auto" => CouplingChoice::Auto,
            "edeel" => CouplingChoice::Edeel,
            "mulliken_hush" | "mh" => CouplingChoice::MullikenHush,
            "gmh" | "generalized_mulliken_hush" => CouplingChoice::GeneralizedMullikenHush,
            "fcd" | "fragment_charge_difference" => CouplingChoice::FragmentChargeDifference,
            "projection" => CouplingChoice::Projection,
            other => CouplingChoice::Given(
                other.parse::<f64>().map_err(|_| {
                    MoptError::parse(format!(
                        "-et_coupling: auto, edeel, mulliken_hush, gmh, fcd, projection, or a value in eV, \
                         got '{other}'"
                    ))
                })? * Units::EV_TO_HARTREE,
            ),
        };
        let config = Self {
            base,
            method,
            carrier: Carrier::parse(p.get_str("et_carrier", "hole"))?,
            donor,
            acceptor,
            bridge,
            charges,
            multiplicities,
            hopping_multiplicities,
            solvent,
            alphas: alphas(p.get_str("et_alpha", "1,0,0.1"))?,
            coupling,
            temperature: p.get_positive("et_temperature", "-et_temperature", 298.15)?,
            final_start: p.get_opt_str("et_final").map(PathBuf::from),
            states: p.get_usize("et_states", 10)?,
            free_energy: match p.get_str("et_free_energy", "on").trim() {
                "on" => true,
                "off" => false,
                other => {
                    return Err(MoptError::parse(format!(
                        "-et_free_energy is on or off, got '{other}'"
                    )))
                }
            },
            free_energy_given: p.is_present("et_free_energy"),
            thermo: super::optmain::frequency_settings(p)?.thermo,
            frequency_correction_given: p.is_present("freq_corr"),
            crossing_search: CrossingSearch::parse(p.get_str("et_crossing", "projection"))?,
            pair: PairOptions::from_args(p)?,
        };
        config.pair.goes_with(&config.base.calculator_options)?;
        Ok(config)
    }
}

/// The settings of the command line `args` (the options of `etmain`).
pub fn config_from_cli(args: &[&str]) -> MoptResult<EtmainConfig> {
    let p = super::option::parser("etmain", super::spec::ETMAIN).parse(args)?;
    EtmainConfig::from_args(&p)
}

/// The settings of the crossing searches: those of the equilibria with the largest trust radius
/// of a gradient projection with RS-I-RFO ([`super::optmain::PROJECTION_MAX_TRUST_ANGSTROM`],
/// as `optmain -mf opt_mesx` has it) unless `-tr` gives one or the methods are others.
fn crossing_settings(
    settings: &crate::opt::state_machine::OptimizerSettings,
) -> crate::opt::state_machine::OptimizerSettings {
    let methods = if settings.methods.is_empty() {
        crate::opt::registry::default_methods(settings.saddle_order)
    } else {
        settings.methods.clone()
    };
    let rsirfo = methods
        .iter()
        .any(|m| m.to_ascii_lowercase().contains("rsirfo"));
    let mut out = settings.clone();
    if rsirfo && out.trust.max.is_none() {
        out.trust.max = Some(Quantity::new(
            super::optmain::PROJECTION_MAX_TRUST_ANGSTROM * Units::ANGSTROM_TO_BOHR,
        ));
    }
    out
}

/// The model Hessian the optimizations start from: Lindh's unless `-modelhess` names another or
/// `-fc N` asks for exact Hessians (every `N` iterations, the first included; the exact
/// Hessians of the diabatic states, caps included, and of the crossing), which then stay as
/// they are. Measured on the radical anion of 1,4-pentadiene with GFN1-xTB (normal criteria;
/// the equilibria of both states and the crossing; `docs/source/electron_transfer.md`): from
/// Lindh's 57, 58, and 46 iterations (98 s), from the exact Hessian at the start 68, 63, and
/// 44 (100 s), the barriers the same to 0.1 meV; from the unit matrix, on an earlier start,
/// 124, 117, and 114 (226 s) against 50, 48, and 42 from Lindh's.
fn start_hessian(settings: &crate::opt::state_machine::OptimizerSettings) -> Option<String> {
    if settings.model_hessian.is_some() || settings.exact_hessian_interval.is_some() {
        settings.model_hessian.clone()
    } else {
        Some("lindh".to_string())
    }
}

/// The lowest multiplicity of `electrons` electrons.
fn lowest(electrons: i64) -> u32 {
    if electrons.rem_euclid(2) == 0 {
        1
    } else {
        2
    }
}

/// The fragments, the states, and whether the molecule is bridged.
fn layout_of(
    config: &EtmainConfig,
    sys: &MolecularSystem,
) -> MoptResult<(EdeelLayout, EdeelStates)> {
    let bonded = {
        let caps = crate::pes::combine::Caps::of_bonds(sys, &config.donor, LinkPlacement::Scaled);
        !caps.links.is_empty()
    };
    let layout = match &config.bridge {
        Some(b) if b.is_empty() => EdeelLayout::separate(&config.donor, &config.acceptor)?,
        Some(b) => EdeelLayout::bridged(
            sys,
            &config.donor,
            b,
            &config.acceptor,
            LinkPlacement::Scaled,
        )?,
        None if !bonded => EdeelLayout::separate(&config.donor, &config.acceptor)?,
        None => {
            let bridge: Vec<AtomId> = sys
                .atoms()
                .filter(|a| !config.donor.contains(a) && !config.acceptor.contains(a))
                .collect();
            EdeelLayout::bridged(
                sys,
                &config.donor,
                &bridge,
                &config.acceptor,
                LinkPlacement::Scaled,
            )?
        }
    };
    let electrons = |atoms: &[AtomId], caps: usize, charge: i32| -> i64 {
        atoms
            .iter()
            .map(|a| i64::from(sys.element(*a).atomic_number()))
            .sum::<i64>()
            + caps as i64
            - i64::from(charge)
    };
    let [qd, qa] = config.charges;
    let caps =
        |f: &crate::pes::combine::EdeelFragment| f.caps.as_ref().map_or(0, |c| c.links.len());
    let whole: Vec<AtomId> = sys.atoms().collect();
    let qc = qd + qa - layout.bridge_charge;
    let m = config.multiplicities.unwrap_or([
        lowest(electrons(&whole, 0, qc)),
        lowest(electrons(&layout.donor.atoms, caps(&layout.donor), qd)),
        lowest(electrons(&layout.donor.atoms, caps(&layout.donor), qd - 1)),
        lowest(electrons(
            &layout.acceptor.atoms,
            caps(&layout.acceptor),
            qa,
        )),
        lowest(electrons(
            &layout.acceptor.atoms,
            caps(&layout.acceptor),
            qa - 1,
        )),
    ]);
    let states = EdeelStates {
        complex_without: SpinCharge::new(qc, m[0]),
        donor_without: SpinCharge::new(qd, m[1]),
        donor_with: SpinCharge::new(qd - 1, m[2]),
        acceptor_without: SpinCharge::new(qa, m[3]),
        acceptor_with: SpinCharge::new(qa - 1, m[4]),
    };
    Ok((layout, states))
}

/// What a run gives back.
#[derive(Debug, Clone)]
pub struct EtmainResult {
    /// The run directory.
    pub directory: PathBuf,
    /// The result of `-et_method edeel`.
    pub transfer: Option<TransferResult>,
    /// The transfer between two separate molecules.
    pub pair: Option<PairResult>,
    /// The result of `-et_method hopping`.
    pub hopping: Option<HoppingResult>,
}

/// The directory of a run of `input`: the one to restart in, or a new one below `base` named
/// after the input, `tag`, and the time.
fn run_directory(config: &EtmainConfig, input: &Path, base: &Path, tag: &str) -> PathBuf {
    match &config.base.restart_dir {
        Some(d) => d.clone(),
        None => {
            let now = DateTime::now_utc();
            let stem = crate::core_infra::paths::run_stem(base, &now.date_dir(), input);
            PathBuf::from(format!(
                "{}_{tag}_{}",
                stem.to_string_lossy(),
                now.timestamp()
            ))
        }
    }
}

fn ev(h: f64) -> f64 {
    h * Units::HARTREE_TO_EV
}

fn in_ev(v: Option<f64>) -> String {
    v.map_or_else(String::new, |x| format!("{:.6e}", ev(x)))
}

fn log10_of(k: Option<f64>) -> String {
    k.map_or_else(String::new, |v| format!("{:.4}", v.log10()))
}

/// Run `etmain` on its inputs.
pub fn run_with(
    config: &EtmainConfig,
    base: &Path,
    console: Option<Level>,
    registry: &CalculatorRegistry,
) -> MoptResult<Vec<EtmainResult>> {
    let mut out = Vec::new();
    for input in &config.base.inputs {
        out.push(run_one(config, input, base, console, registry).context(input.display())?);
    }
    Ok(out)
}

fn run_one(
    config: &EtmainConfig,
    input: &Path,
    base: &Path,
    console: Option<Level>,
    registry: &CalculatorRegistry,
) -> MoptResult<EtmainResult> {
    if config.base.initial_hessian.is_some() {
        return Err(MoptError::config(
            "etmain: -ih reads one Hessian for one optimization, and etmain runs several (the \
             equilibria of both states and the crossings); -fc N computes exact Hessians in \
             each of them",
        ));
    }
    if config.method == EtMethod::Hopping {
        return run_hopping_one(config, input, base, console, registry);
    }
    let spin = config.base.state.of_file(input)?;
    let start = read_xyz_file(input, spin, None)?;
    let evaluations_before = registry.counts();
    let (layout, states) = layout_of(config, &start)?;
    if start.spin_charge.charge != states.complex_without.charge - 1 {
        return Err(MoptError::config(format!(
            "etmain: the structure (charge {}) is the system with the moving electron, so its \
             charge is that of the two fragments without it ({}) less one",
            start.spin_charge.charge, states.complex_without.charge
        )));
    }
    let calc = registry.create(
        &config.base.calculator,
        &config.base.calculator_options,
        &start,
    )?;
    let dir = run_directory(config, input, base, "ET");
    std::fs::create_dir_all(&dir)?;
    let journal = RunJournal::open_with(&dir, registry.replay())?;
    let journaled = journal.wrap("main", calc.as_ref());
    let log = console.map_or_else(Logger::silent, Logger::console);
    log.add_file(dir.join("mopt.log"), Level::Debug)?;
    log.info(&format!(
        "mopt-rs {} etmain: {}",
        crate::VERSION,
        input.display()
    ));
    log.info(&format!("Calculator: {}", calc.description()));
    for paper in calc.citations() {
        log.info(&format!("Reference: {paper}"));
    }
    let caps =
        |f: &crate::pes::combine::EdeelFragment| f.caps.as_ref().map_or(0, |c| c.links.len());
    log.info(&if layout.is_bridged() {
        format!(
            "Fragments: a molecule of donor ({} atoms), bridge ({} atoms), and acceptor ({} \
             atoms); the donor-bridge fragment of {} atoms with {} hydrogen caps, the \
             bridge-acceptor fragment of {} atoms with {}",
            config.donor.len(),
            layout.bridge.len(),
            config.acceptor.len(),
            layout.donor.atoms.len(),
            caps(&layout.donor),
            layout.acceptor.atoms.len(),
            caps(&layout.acceptor)
        )
    } else {
        format!(
            "Fragments: separate molecules (donor {} atoms, acceptor {} atoms)",
            layout.donor.atoms.len(),
            layout.acceptor.atoms.len()
        )
    });
    log.info(&format!("States (charge, multiplicity): {states:?}"));
    let journaled = Narrated::new(&journaled, log.clone(), "evaluation");
    let calcs = CalculatorSet::single(&journaled);
    let final_start = match &config.final_start {
        Some(path) => Some(read_xyz_file(path, spin, None)?),
        None => None,
    };
    let multiplicity = start.spin_charge.multiplicity;
    let coupling: Box<dyn CouplingSource> = match &config.coupling {
        // The paper's coupling goes with its rate constant.
        CouplingChoice::Auto if !layout.is_bridged() && config.pair.rate == RateChoice::Edeel => {
            Box::new(EdeelCoupling {
                states,
                multiplicity,
            })
        }
        CouplingChoice::Projection | CouplingChoice::Auto if !layout.is_bridged() => {
            Box::new(ProjectionCoupling {
                layout: layout.clone(),
                states,
                window: PROJECTION_WINDOW,
            })
        }
        CouplingChoice::Projection => {
            return Err(MoptError::config(
                "-et_coupling projection is for two separate molecules",
            ))
        }
        CouplingChoice::Given(v) => Box::new(GivenCoupling(*v)),
        CouplingChoice::Edeel => Box::new(EdeelCoupling {
            states,
            multiplicity,
        }),
        CouplingChoice::MullikenHush => Box::new(MullikenHushCoupling {
            states,
            multiplicity,
            count: config.states,
        }),
        CouplingChoice::GeneralizedMullikenHush | CouplingChoice::FragmentChargeDifference => {
            let formula = if config.coupling == CouplingChoice::GeneralizedMullikenHush {
                ExcitedStateFormula::GeneralizedMullikenHush
            } else {
                ExcitedStateFormula::FragmentChargeDifference
            };
            let index = |atoms: &[AtomId]| atoms.iter().map(|a| a.index()).collect::<Vec<_>>();
            Box::new(ExcitedStateCoupling {
                states,
                multiplicity,
                count: config.states,
                formula,
                fragments: [index(&config.donor), index(&config.acceptor)],
            })
        }
        CouplingChoice::Auto => Box::new(AutoCoupling::new(
            MullikenHushCoupling {
                states,
                multiplicity,
                count: config.states,
            },
            EdeelCoupling {
                states,
                multiplicity,
            },
        )),
    };
    log.info(&format!("Coupling: {}", coupling.name()));
    let optimizer = crate::opt::state_machine::OptimizerSettings {
        rigid_body_invariant: calc.is_rigid_body_invariant(),
        model_hessian: start_hessian(&config.base.settings),
        ..config.base.settings.clone()
    };
    if !layout.is_bridged() {
        return run_pair(
            config,
            &start,
            (&layout, &states, coupling.as_ref()),
            optimizer,
            &calcs,
            dir,
            &log,
            &|| {
                registry
                    .counts()
                    .since(&evaluations_before)
                    .line("this input")
            },
        );
    }
    let settings = TransferSettings {
        temperature: config.temperature,
        solvent: config.solvent,
        alphas: config.alphas.clone(),
        crossing_optimizer: crossing_settings(&optimizer),
        optimizer,
        thermo: config.free_energy.then_some(config.thermo),
        crossing_search: config.crossing_search,
    };
    log.info(if config.free_energy {
        "Barriers: the electronic energies with the solvent shift, and the free energies from \
         the harmonic thermal corrections at the initial equilibrium and within the seam at \
         each crossing"
    } else {
        "Barriers: the electronic energies with the solvent shift"
    });
    // Every iteration of every optimization (the equilibria, then the crossings in the order
    // of the scan) to the log and to one trajectory.
    let mut progress = ProgressLog::new(log.clone(), settings.optimizer.criteria);
    let mut files = RunFiles::new(&dir, "et")?;
    let mut stop = StopFile::new(&dir, log.clone());
    let mut observers: [&mut dyn Observer; 3] = [&mut progress, &mut files, &mut stop];
    let transfer = run_transfer(
        &layout,
        &states,
        coupling.as_ref(),
        &start,
        final_start.as_ref(),
        &settings,
        &calcs,
        &mut observers,
    )?;
    log.info(&format!("Coupling used: {}", coupling.name()));
    write_outputs(&dir, &transfer, config.temperature, &log)?;
    log.info(
        &registry
            .counts()
            .since(&evaluations_before)
            .line("this input"),
    );
    log.flush();
    Ok(EtmainResult {
        directory: dir,
        transfer: Some(transfer),
        pair: None,
        hopping: None,
    })
}

/// Orbitals within this energy (Hartree) of the highest occupied one of the two molecules take
/// part in the coupling by the projection method: the d orbitals of a metal complex that would
/// be degenerate without its distortions.
const PROJECTION_WINDOW: f64 = 0.01;

/// The electron transfer between two separate molecules.
#[allow(clippy::too_many_arguments)]
fn run_pair(
    config: &EtmainConfig,
    start: &MolecularSystem,
    (layout, states, coupling): (&EdeelLayout, &EdeelStates, &dyn CouplingSource),
    optimizer: crate::opt::state_machine::OptimizerSettings,
    calcs: &CalculatorSet<'_>,
    dir: PathBuf,
    log: &Logger,
    counts: &dyn Fn() -> String,
) -> MoptResult<EtmainResult> {
    if config.solvent.is_some() {
        return Err(MoptError::config(
            "-et_lambda_s is for a transfer within one molecule; two separate molecules take \
             -et_medium",
        ));
    }
    if config.pair.rate == RateChoice::Pair && config.coupling == CouplingChoice::Edeel {
        log.warn(
            "-et_coupling edeel with -et_rate pair: V11 has the attraction between the moving electron and \
             the charge of the acceptor as that of two points here, so that what is left of \
             V11 - E(n+m+1) is not a coupling alone; -et_coupling projection has none of it",
        );
    }
    let in_calculator = config.base.calculator_options.solvation.as_ref();
    if config.pair.rate != RateChoice::Encounter {
        // The procedure of the paper has neither a continuum of spheres nor molecules that do not touch.
        if config.pair.medium.is_some() && config.pair.rate == RateChoice::Edeel {
            return Err(MoptError::config(
                "-et_medium with parts of the barrier for the solvent belongs to -et_rate pair or \
                 encounter; -et_rate edeel (the default) takes the energies of the calculator as they are, as \
                 the paper does with a solvent model in its calculations: give the calculator one \
                 (-os gxtb_rs -cpcm water, -xtb GFN2-xTB -alpb acetonitrile)",
            ));
        }
        if !config.pair.contact {
            return Err(MoptError::config(
                "-et_contact off belongs to -et_rate encounter; the crossings of -et_rate edeel (the \
                 default) and of pair are those of the whole pair",
            ));
        }
    }
    let thermo = config.free_energy.then_some(ThermoSettings {
        temperature: config.temperature,
        // The multiplicities of the molecules cancel: the electron finds the same number of spin
        // states before and at the crossing.
        multiplicity: 1,
        quasi_harmonic: if config.frequency_correction_given {
            config.thermo.quasi_harmonic
        } else {
            QuasiHarmonic::Truhlar
        },
        ..config.thermo
    });
    let crossing_states = config.pair.crossing_multiplicities.map(|m| {
        let with = |sc: SpinCharge, m: u32| SpinCharge::new(sc.charge, m);
        EdeelStates {
            complex_without: with(states.complex_without, m[0]),
            donor_without: with(states.donor_without, m[1]),
            donor_with: with(states.donor_with, m[2]),
            acceptor_without: with(states.acceptor_without, m[3]),
            acceptor_with: with(states.acceptor_with, m[4]),
        }
    });
    if let Some(s) = &crossing_states {
        s.validate()?;
        log.info(&format!(
            "States at the crossings (charge, multiplicity): {s:?}"
        ));
    }
    if config.pair.rate != RateChoice::Encounter {
        log.info(if config.pair.rate == RateChoice::Pair {
            "Rate constant: kappa Gamma (k_B T / h) exp(-dG / k_B T) within the pair, with \
             dG = G(SX) - G(pair) - V12 from the minimum of the initial state at the same distance, \
             times the constant of the precursor complex. Without -et_medium the work of bringing the \
             two molecules together is left out of it"
        } else {
            "Rate constant: that of the paper of EDEEL (RSC Adv. 2023, 13, 32097), \
             kappa (R T / p) (k_B T / h) exp(-dG / k_B T) with dG = G(SX) - G(D) - G(A) - V12, \
             no tunnelling"
        });
        log.info(&match &thermo {
            Some(t) => format!(
                "Free energies: harmonic, {:?} below {} cm^-1; the crossing{} without the directions \
                 across the seam and between the centres{}",
                t.quasi_harmonic,
                t.cutoff,
                if config.pair.rate == RateChoice::Pair {
                    " and the pair"
                } else {
                    ""
                },
                if config.pair.rate == RateChoice::Edeel {
                    ", with -4.3 kcal/mol for the restricted mobility of the pair"
                } else {
                    ""
                }
            ),
            None => "Free energies: left out (-et_free_energy off), electronic energies in their \
                     place"
                .to_string(),
        });
        if config.pair.rate == RateChoice::Edeel {
            let [with, without] = [states.donor_with.charge, states.acceptor_without.charge];
            if with * without > 0 && in_calculator.is_none() {
                log.warn(&format!(
                    "Two ions of the charges {with:+} and {without:+} with no solvent of -cpcm or -alpb: \
                     their repulsion is most of the barrier, V12 = V11 - E(n+m+1) holds the attraction \
                     between the moving electron and the charge of the acceptor, and the rate \
                     constant is no number to compare with a measurement in solution. A solvent: \
                     -os gxtb_rs -cpcm water (acetonitrile, ...), or -et_rate pair -et_medium water; \
                     nothing is taken unasked. (A solvent of the calculator's own options is not \
                     seen here.)"
                ));
            }
        }
    } else {
        let what = "Barriers with -et_rate encounter are electronic energies";
        if config.free_energy_given && config.free_energy {
            log.warn(&format!(
                "{what}: -et_free_energy on has no effect on them (-et_rate edeel and pair have free energies)"
            ));
        } else {
            log.info(what);
        }
    }
    let centres = config.pair.centres_of(start, layout);
    let here = centre_distance(start, &centres);
    let step = 0.3 * Units::ANGSTROM_TO_BOHR;
    let distances = if config.pair.distances.is_empty() {
        (-2..=2).map(|k| here + f64::from(k) * step).collect()
    } else {
        config.pair.distances.clone()
    };
    let angstrom = Units::BOHR_TO_ANGSTROM;
    log.info(&format!(
        "Donor-acceptor distance between {} and {} atom(s): {:.3} Angstrom in the input; \
         crossings at {}",
        centres[0].len(),
        centres[1].len(),
        here * angstrom,
        distances
            .iter()
            .map(|r| format!("{:.2}", r * angstrom))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    log.info(&match (&config.pair.medium, in_calculator) {
        (None, Some((kind, solvent))) => format!(
            "Medium: {solvent}, by -{kind} of the calculator, in every energy, gradient and Hessian"
        ),
        (None, None) => {
            "Medium: gas (the bare repulsion or attraction of the charges is in the barrier)"
                .to_string()
        }
        (Some(m), _) => format!(
            "Medium: dielectric constant {}, optical {}, ionic strength {} mol/L; the molecules \
             are calculated without it, and its parts of the barrier are those of two charged \
             spheres (an approximation)",
            m.dielectric, m.optical, m.ionic_strength
        ),
    });
    let settings = PairSettings {
        temperature: config.temperature,
        centres,
        distances,
        contact: config.pair.contact,
        medium: config.pair.medium,
        radii: config.pair.radii,
        crossing_optimizer: crossing_settings(&optimizer),
        optimizer,
        crossing_states,
        rate: match config.pair.rate {
            RateChoice::Edeel => PairRate::Edeel(thermo),
            RateChoice::Pair => PairRate::Pair(thermo),
            RateChoice::Encounter => PairRate::Encounter,
        },
    };
    let mut progress = ProgressLog::new(log.clone(), settings.optimizer.criteria);
    let mut files = RunFiles::new(&dir, "et")?;
    let mut stop = StopFile::new(&dir, log.clone());
    let mut observers: [&mut dyn Observer; 3] = [&mut progress, &mut files, &mut stop];
    let pair = run_pair_transfer(
        layout,
        states,
        coupling,
        start,
        &settings,
        calcs,
        &mut observers,
    )?;
    write_pair(&dir, &pair, config.temperature, log)?;
    log.info(&counts());
    log.flush();
    Ok(EtmainResult {
        directory: dir,
        transfer: None,
        pair: Some(pair),
        hopping: None,
    })
}

/// The files and the lines of a transfer between two molecules.
fn write_pair(dir: &Path, r: &PairResult, temperature: f64, log: &Logger) -> MoptResult<()> {
    let angstrom = Units::BOHR_TO_ANGSTROM;
    for (m, name) in r.molecules.iter().zip(["donor", "acceptor"]) {
        for (k, with) in ["without", "with"].iter().enumerate() {
            std::fs::write(
                dir.join(format!("{name}_{with}.xyz")),
                format_xyz_system(&m.equilibria[k], None),
            )?;
            if !m.converged[k] {
                log.warn(&format!(
                    "The equilibrium of the {name} {with} the moving electron did not converge"
                ));
            }
        }
    }
    log.info(&format!(
        "Molecules alone: reaction energy {:.4} eV; four-point reorganization energies {:.4} \
         and {:.4} eV; radii {:.2} and {:.2} Angstrom",
        ev(r.reaction_energy),
        ev(r.four_point[0]),
        ev(r.four_point[1]),
        r.radii[0] * angstrom,
        r.radii[1] * angstrom
    ));
    let mut traj = String::new();
    let mut csv = String::from(
        "distance_A,converged,gap_eV,distortion_donor_eV,distortion_acceptor_eV,contact_eV,\
         work_eV,lambda_out_eV,solvent_eV,barrier_eV,coupling_eV,adiabatic_barrier_eV,\
         nu_in_cm1,lambda_in_eV,log10_Gamma,kappa_el,log10_k,dG_na_eV,lambda_eV,dG_eV,\
         barrier_from_pair_eV,seam_imaginary,log10_k_first_order\n",
    );
    for c in &r.crossings {
        traj.push_str(&format_xyz_system(&c.system, None));
        let inner = |f: &dyn Fn(&crate::kinetics::rate::inner_sphere::InnerSphere) -> String| {
            c.inner.as_ref().map_or_else(String::new, f)
        };
        csv.push_str(
            &[
                format!("{:.4}", c.distance * angstrom),
                c.converged.to_string(),
                format!("{:.6}", ev(c.energies[0] - c.energies[1])),
                format!("{:.6}", ev(c.distortion[0])),
                format!("{:.6}", ev(c.distortion[1])),
                format!("{:.6}", ev(c.contact)),
                format!("{:.6}", ev(c.work)),
                format!("{:.6}", ev(c.outer)),
                format!("{:.6}", ev(c.solvent)),
                format!("{:.6}", ev(c.barrier)),
                in_ev(c.coupling.as_ref().ok().copied()),
                in_ev(c.adiabatic_barrier),
                inner(&|p| format!("{:.1}", p.wavenumber())),
                inner(&|p| format!("{:.6}", ev(p.reorganization))),
                c.tunnelling
                    .map_or_else(String::new, |t| format!("{:.4}", t.log10())),
                c.transmission
                    .map_or_else(String::new, |k| format!("{k:.4}")),
                log10_of(c.rate),
                in_ev(c.edeel.map(|e| e.nonadiabatic)),
                in_ev(c.edeel.and_then(|e| e.reorganization)),
                in_ev(c.edeel.and_then(|e| e.adiabatic)),
                in_ev(c.edeel.and_then(|e| e.from_pair).map(|p| p.0)),
                c.edeel
                    .map_or_else(String::new, |e| e.imaginary.to_string()),
                log10_of(c.first_order),
            ]
            .join(","),
        );
        csv.push('\n');
        if let Some(why) = &c.pair_failure {
            log.warn(&format!(
                "The pair could not be relaxed at {:.2} Angstrom, {}: {why}",
                c.distance * angstrom,
                if c.edeel.is_some() {
                    "so that the height of the crossing above it is left out"
                } else {
                    "so that there is no rate constant of -et_rate pair there"
                }
            ));
        }
        if let Some(e) = &c.edeel {
            log.info(&format!(
                "Free energies at {:.2} Angstrom: crossing {:.4} eV above {} (without the \
                 coupling), lambda {}, with the coupling {}{}",
                c.distance * angstrom,
                ev(e.nonadiabatic),
                if c.first_order.is_some() {
                    "the relaxed pair"
                } else {
                    "the two molecules alone"
                },
                e.reorganization.map_or_else(
                    || "- (that of the molecules alone is taken)".to_string(),
                    |v| format!("{:.4} eV", ev(v))
                ),
                e.adiabatic
                    .map_or_else(|| "-".to_string(), |v| format!("{:.4} eV", ev(v))),
                e.from_pair.map_or_else(String::new, |(v, ok)| format!(
                    "; electronic energy of the crossing {:.4} eV above the relaxed pair at this \
                     distance{}",
                    ev(v),
                    if ok { "" } else { " (not converged)" }
                )),
            ));
            if e.imaginary > 0 {
                log.warn(&format!(
                    "The crossing at {:.2} Angstrom has {} imaginary frequencies within the seam; they \
                     are left out of its free energy",
                    c.distance * angstrom,
                    e.imaginary
                ));
            }
        }
        log.info(&format!(
            "Crossing at {:.2} Angstrom{}: electronic barrier from the molecules alone {:.4} eV = work {:.4} + molecules {:.4} + \
             solvent {:.4}{}; {}",
            c.distance * angstrom,
            if c.converged { "" } else { " (not converged)" },
            ev(c.barrier),
            ev(c.work),
            ev(c.distortion[0] + c.distortion[1]),
            ev(c.solvent),
            if r.crossings.is_empty() || c.solvent != 0.0 || c.work != 0.0 {
                String::new()
            } else {
                format!(
                    " + what they do to each other {:.4}",
                    ev(c.barrier - c.distortion[0] - c.distortion[1])
                )
            },
            match &c.coupling {
                Ok(v) => format!(
                    "coupling {:.4} eV, {}log10 k = {}",
                    ev(*v),
                    c.first_order.map_or_else(String::new, |k| format!(
                        "log10 k within the pair = {:.2} (1/s), ",
                        k.log10()
                    )),
                    c.rate
                        .map_or_else(|| "-".to_string(), |k| format!("{:.2}", k.log10()))
                ),
                Err(why) => format!("no coupling ({why})"),
            }
        ));
    }
    std::fs::write(dir.join("crossings.xyz"), traj)?;
    std::fs::write(dir.join("et_pair.csv"), csv)?;
    let number = |v: Option<f64>| v.map_or_else(|| "null".to_string(), |x| format!("{x}"));
    std::fs::write(
        dir.join("et_pair.json"),
        format!(
            "{{\n  \"temperature_K\": {temperature},\n  \"reaction_energy_eV\": {},\n  \
             \"four_point_reorganization_eV\": [{}, {}],\n  \"radii_A\": [{}, {}],\n  \
             \"distance_A\": {},\n  \"log10_k\": {},\n  \"log10_k_with_diffusion\": {}\n}}\n",
            ev(r.reaction_energy),
            ev(r.four_point[0]),
            ev(r.four_point[1]),
            r.radii[0] * angstrom,
            r.radii[1] * angstrom,
            number(r.best.map(|(d, _)| d * angstrom)),
            number(r.best.map(|(_, k)| k)),
            number(r.with_diffusion),
        ),
    )?;
    if let Some((d, k)) = r.best {
        log.info(&format!(
            "Largest rate constant: log10 k = {k:.2} (L/mol/s) at {:.2} Angstrom{}",
            d * angstrom,
            r.with_diffusion.map_or_else(String::new, |x| format!(
                "; {x:.2} with the diffusion of the two molecules"
            ))
        ));
        let ends = r.crossings.iter().map(|c| c.distance);
        let (low, high) = ends.fold((f64::MAX, f64::MIN), |(a, b), x| (a.min(x), b.max(x)));
        if r.crossings.len() > 1 && (d - low < 1e-6 || high - d < 1e-6) {
            log.warn(
                "The largest rate constant is at an end of the distances: give others with \
                 -et_distance; without -et_contact on nothing keeps the molecules apart, so the \
                 smallest distance to take is their contact",
            );
        }
    }
    Ok(())
}

/// `etmain -et_method hopping` on one input: the pair in the charges of its molecules without
/// the carrier.
fn run_hopping_one(
    config: &EtmainConfig,
    input: &Path,
    base: &Path,
    console: Option<Level>,
    registry: &CalculatorRegistry,
) -> MoptResult<EtmainResult> {
    let spin = config.base.state.of_file(input)?;
    let pair = read_xyz_file(input, spin, None)?;
    let evaluations_before = registry.counts();
    let calc = registry.create(
        &config.base.calculator,
        &config.base.calculator_options,
        &pair,
    )?;
    let dir = run_directory(config, input, base, "HOP");
    std::fs::create_dir_all(&dir)?;
    let journal = RunJournal::open_with(&dir, registry.replay())?;
    let journaled = journal.wrap("main", calc.as_ref());
    let log = console.map_or_else(Logger::silent, Logger::console);
    log.add_file(dir.join("mopt.log"), Level::Debug)?;
    log.info(&format!(
        "mopt-rs {} etmain -et_method hopping: {}",
        crate::VERSION,
        input.display()
    ));
    log.info(&format!("Calculator: {}", calc.description()));
    for paper in calc.citations() {
        log.info(&format!("Reference: {paper}"));
    }
    log.info(&format!(
        "Molecules: the first of {} atoms (the {} starts on it), the second of {} atoms; \
         their charges without the carrier {} and {}",
        config.donor.len(),
        config.carrier.name(),
        config.acceptor.len(),
        config.charges[0],
        config.charges[1]
    ));
    let journaled = Narrated::new(&journaled, log.clone(), "evaluation");
    let calcs = CalculatorSet::single(&journaled);
    let settings = HoppingSettings {
        temperature: config.temperature,
        carrier: config.carrier,
        charges: config.charges,
        multiplicities: config.hopping_multiplicities,
        optimizer: crate::opt::state_machine::OptimizerSettings {
            rigid_body_invariant: calc.is_rigid_body_invariant(),
            model_hessian: start_hessian(&config.base.settings),
            ..config.base.settings.clone()
        },
    };
    // Every iteration of the four optimizations to the log and to one trajectory.
    let mut progress = ProgressLog::new(log.clone(), settings.optimizer.criteria);
    let mut files = RunFiles::new(&dir, "hop")?;
    let mut stop = StopFile::new(&dir, log.clone());
    let mut observers: [&mut dyn Observer; 3] = [&mut progress, &mut files, &mut stop];
    let hop = run_hopping(
        &pair,
        &config.donor,
        &config.acceptor,
        &settings,
        &calcs,
        &mut observers,
    )?;
    write_hopping(&dir, &hop, config, &log)?;
    log.info(
        &registry
            .counts()
            .since(&evaluations_before)
            .line("this input"),
    );
    log.flush();
    Ok(EtmainResult {
        directory: dir,
        transfer: None,
        pair: None,
        hopping: Some(hop),
    })
}

/// The log lines and files of a hop.
fn write_hopping(
    dir: &Path,
    h: &HoppingResult,
    config: &EtmainConfig,
    log: &Logger,
) -> MoptResult<()> {
    let mev = |x: f64| x * Units::HARTREE_TO_EV * 1000.0;
    for (m, name) in h.molecules.iter().zip(["a", "b"]) {
        for (k, which) in ["without", "with"].iter().enumerate() {
            std::fs::write(
                dir.join(format!("molecule_{name}_{which}.xyz")),
                format_xyz_system(&m.equilibria[k], None),
            )?;
            if !m.converged[k] {
                log.warn(&format!(
                    "The equilibrium of molecule {name} {which} the carrier did not converge; \
                     its energies enter the reorganization energy as they are"
                ));
            }
        }
    }
    let t = &h.coupling;
    let degenerate = if t.degeneracy == [1, 1] {
        String::new()
    } else {
        format!(
            "; frontier orbitals degenerate {}-fold and {}-fold, their best-matched \
             combinations",
            t.degeneracy[0], t.degeneracy[1]
        )
    };
    log.info(&format!(
        "Transfer integral (projection method): J_eff = {:.3} meV (J = {:.3} meV, S_ab = \
         {:.5}, site energies {:.4} and {:.4} eV{degenerate})",
        mev(t.effective),
        mev(t.coupling),
        t.overlap,
        ev(t.site_energies[0]),
        ev(t.site_energies[1])
    ));
    log.info(&format!(
        "Reorganization energy (four-point): {:.4} eV from the first molecule to the second, \
         {:.4} eV back; the rates take the mean, {:.4} eV",
        ev(h.reorganization[0]),
        ev(h.reorganization[1]),
        ev(h.mean_reorganization())
    ));
    log.info(&format!(
        "Reaction energy of the hop from the first molecule to the second: {:.4} eV \
         (electronic, each molecule alone)",
        ev(h.reaction_energy)
    ));
    log.info(&format!(
        "Marcus rates at {} K: {:.4e} 1/s to the second molecule (log10 {:.3}), {:.4e} 1/s \
         back (log10 {:.3}); apparent barriers {:.4} and {:.4} eV",
        config.temperature,
        h.rates[0],
        h.rates[0].log10(),
        h.rates[1],
        h.rates[1].log10(),
        ev(h.apparent_barriers[0]),
        ev(h.apparent_barriers[1])
    ));
    let pair = |x: [f64; 2], f: &dyn Fn(f64) -> f64| format!("[{}, {}]", f(x[0]), f(x[1]));
    let converged = |m: &crate::workflow::hopping::HoppingMolecule| {
        format!("[{}, {}]", m.converged[0], m.converged[1])
    };
    let json = format!(
        "{{\n  \"carrier\": \"{}\",\n  \"temperature_K\": {},\n  \"J_eff_meV\": {},\n  \
         \"J_meV\": {},\n  \"overlap\": {},\n  \"site_energies_eV\": {},\n  \
         \"effective_site_energies_eV\": {},\n  \"degeneracy\": [{}, {}],\n  \
         \"reorganization_eV\": {},\n  \"mean_reorganization_eV\": {},\n  \
         \"reaction_energy_eV\": {},\n  \"rates_per_s\": [{:e}, {:e}],\n  \
         \"log10_rates\": [{}, {}],\n  \"apparent_barriers_eV\": {},\n  \
         \"apparent_barriers_kcal_mol\": {},\n  \"converged\": [{}, {}]\n}}\n",
        config.carrier.name(),
        config.temperature,
        mev(t.effective),
        mev(t.coupling),
        t.overlap,
        pair(t.site_energies, &ev),
        pair(t.effective_site_energies, &ev),
        t.degeneracy[0],
        t.degeneracy[1],
        pair(h.reorganization, &ev),
        ev(h.mean_reorganization()),
        ev(h.reaction_energy),
        h.rates[0],
        h.rates[1],
        h.rates[0].log10(),
        h.rates[1].log10(),
        pair(h.apparent_barriers, &ev),
        pair(h.apparent_barriers, &kcal),
        converged(&h.molecules[0]),
        converged(&h.molecules[1])
    );
    std::fs::write(dir.join("hop_summary.json"), json)?;
    Ok(())
}

fn kcal(h: f64) -> f64 {
    h / Units::KCAL_MOL_TO_HARTREE
}

/// The largest rate along the scan as JSON, with the free energy of activation it implies.
fn best_json(best: Option<(f64, f64)>, temperature: f64) -> String {
    best.map_or_else(
        || "null".to_string(),
        |(a, k)| {
            let g = apparent_barrier(10f64.powf(k), temperature);
            format!(
                "{{\"alpha_SA\": {a}, \"log10_k\": {k}, \"apparent_barrier_eV\": {}, \
                 \"apparent_barrier_kcal_mol\": {}}}",
                ev(g),
                kcal(g)
            )
        },
    )
}

fn write_outputs(dir: &Path, r: &TransferResult, temperature: f64, log: &Logger) -> MoptResult<()> {
    std::fs::write(
        dir.join("eq_initial.xyz"),
        format_xyz_system(&r.initial.0, None),
    )?;
    std::fs::write(
        dir.join("eq_final.xyz"),
        format_xyz_system(&r.final_state.0, None),
    )?;
    let mut traj = String::new();
    let mut csv = String::from(
        "alpha_SA,converged,V11_eV,V22_eV,shift_initial_eV,shift_final_eV,barrier_eV,\
         free_barrier_eV,seam_imaginary,inner_barrier_eV,coupling_eV,coupling_from_others,\
         reorganization_eV,nu_in_cm1,dE_in0_eV,lambda_in_eV,log10_Gamma,log10_k_marcus,\
         log10_k_marcus_G,apparent_barrier_marcus_eV,zn_type,log10_k_zn,log10_k_zn_G,\
         apparent_barrier_zn_eV,log10_k_mlj,solvent_eV,donor_eV,acceptor_eV\n",
    );
    let apparent = |k: Option<f64>| {
        k.map_or_else(String::new, |v| {
            format!("{:.6}", ev(apparent_barrier(v, temperature)))
        })
    };
    let at = |c: &CrossingResult| {
        c.alpha.map_or_else(
            || "without solvent".to_string(),
            |a| format!("alpha_SA = {a:.2}"),
        )
    };
    for c in &r.crossings {
        traj.push_str(&format_xyz_system(&c.system, None));
        let zn = c.zhu_nakamura.map(|z| z.rate);
        let zn_free = c.zhu_nakamura_free.map(|z| z.rate);
        let fields = [
            c.alpha.map_or_else(String::new, |a| format!("{a:.3}")),
            c.converged.to_string(),
            format!("{:.6}", ev(c.v11 - r.initial.1)),
            format!("{:.6}", ev(c.v22 - r.initial.1)),
            format!("{:.6}", ev(c.shifts[0])),
            format!("{:.6}", ev(c.shifts[1])),
            format!("{:.6}", ev(c.barrier)),
            c.free_energy_barrier
                .map_or_else(String::new, |g| format!("{:.6}", ev(g))),
            c.seam_imaginary.to_string(),
            format!("{:.6}", ev(c.inner_barrier)),
            in_ev(c.coupling),
            c.coupling_from_others.to_string(),
            in_ev(c.reorganization),
            c.inner
                .map_or_else(String::new, |p| format!("{:.1}", p.wavenumber())),
            c.inner
                .map_or_else(String::new, |p| format!("{:.6}", ev(p.reaction_energy))),
            c.inner
                .map_or_else(String::new, |p| format!("{:.6}", ev(p.reorganization))),
            c.tunnelling
                .map_or_else(String::new, |t| format!("{:.4}", t.log10())),
            log10_of(c.marcus),
            log10_of(c.marcus_free),
            apparent(c.marcus_free.or(c.marcus)),
            c.zhu_nakamura
                .map_or_else(String::new, |z| format!("{:?}", z.kind)),
            log10_of(zn),
            log10_of(zn_free),
            apparent(zn_free.or(zn)),
            log10_of(c.marcus_levich_jortner),
            format!("{:.6}", ev(c.decomposition.solvent)),
            format!("{:.6}", ev(c.decomposition.donor)),
            format!("{:.6}", ev(c.decomposition.acceptor)),
        ];
        csv.push_str(&fields.join(","));
        csv.push('\n');
        if let Some(note) = &c.coupling_note {
            log.info(&format!(
                "Crossing at {}: no coupling of its own ({note})",
                at(c)
            ));
        }
        if c.seam_imaginary > 0 {
            log.warn(&format!(
                "Crossing at {}: {} imaginary frequencies within the seam (not a minimum of \
                 it; left out of its free energy)",
                at(c),
                c.seam_imaginary
            ));
        }
        let rate =
            |k: Option<f64>| k.map_or_else(|| "-".to_string(), |v| format!("{:.2}", v.log10()));
        log.info(&format!(
            "Crossing at {}: dE = {:.4} eV ({:.2} kcal/mol){}; log10 k: Marcus {} (dG: {}), \
             Zhu-Nakamura {} (dG: {})",
            at(c),
            ev(c.barrier),
            kcal(c.barrier),
            c.free_energy_barrier.map_or_else(String::new, |g| format!(
                ", dG = {:.4} eV ({:.2} kcal/mol)",
                ev(g),
                kcal(g)
            )),
            rate(c.marcus),
            rate(c.marcus_free),
            rate(zn),
            rate(zn_free),
        ));
    }
    std::fs::write(dir.join("crossings.xyz"), traj)?;
    std::fs::write(dir.join("et_scan.csv"), csv)?;
    let number = |v: Option<f64>| v.map_or_else(|| "null".to_string(), |x| format!("{x}"));
    std::fs::write(
        dir.join("et_summary.json"),
        format!(
            "{{\n  \"crossings\": {},\n  \"temperature_K\": {temperature},\n  \
             \"initial_energy_hartree\": {},\n  \"initial_free_energy_hartree\": {},\n  \
             \"marcus_with_tunnelling\": {},\n  \"zhu_nakamura\": {},\n  \
             \"marcus_with_tunnelling_free_energy\": {},\n  \"zhu_nakamura_free_energy\": \
             {},\n  \"marcus_levich_jortner\": {}\n}}\n",
            r.crossings.len(),
            r.initial.1,
            number(r.initial_free_energy),
            best_json(r.best_marcus, temperature),
            best_json(r.best_zhu_nakamura, temperature),
            best_json(r.best_marcus_free, temperature),
            best_json(r.best_zhu_nakamura_free, temperature),
            best_json(r.best_marcus_levich_jortner, temperature),
        ),
    )?;
    let report = |name: &str, best: Option<(f64, f64)>| {
        if let Some((a, k)) = best {
            let g = apparent_barrier(10f64.powf(k), temperature);
            log.info(&format!(
                "Largest {name}: log10 k = {k:.2} at alpha_SA = {a:.2} (apparent free energy of \
                 activation {:.4} eV, {:.2} kcal/mol)",
                ev(g),
                kcal(g)
            ));
        }
    };
    report("Marcus rate with Scher-Holstein tunnelling", r.best_marcus);
    report("Zhu-Nakamura rate", r.best_zhu_nakamura);
    report(
        "Marcus rate with the free energies of activation",
        r.best_marcus_free,
    );
    report(
        "Zhu-Nakamura rate with the free energies of activation",
        r.best_zhu_nakamura_free,
    );
    report("Marcus-Levich-Jortner rate", r.best_marcus_levich_jortner);
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn config(extra: &[&str]) -> EtmainConfig {
        let mut args = vec!["a.xyz", "-et_donor", "1-2", "-et_acceptor", "4-5"];
        args.extend_from_slice(extra);
        config_from_cli(&args).unwrap()
    }

    #[test]
    fn the_optimizations_start_from_lindh_unless_told_otherwise() {
        // The default: Lindh's model Hessian.
        let plain = config(&[]);
        assert_eq!(
            start_hessian(&plain.base.settings).as_deref(),
            Some("lindh")
        );
        // Exact Hessians stay exact: no model Hessian is put in their place.
        let exact = config(&["-fc", "5"]);
        assert_eq!(exact.base.settings.exact_hessian_interval, Some(5));
        assert_eq!(start_hessian(&exact.base.settings), None);
        // Another model Hessian by name.
        let swart = config(&["-modelhess", "swart"]);
        assert_eq!(
            start_hessian(&swart.base.settings).as_deref(),
            Some("swart")
        );
    }

    #[test]
    fn the_crossing_searches_have_the_largest_trust_radius_of_a_gradient_projection() {
        let cap = super::super::optmain::PROJECTION_MAX_TRUST_ANGSTROM * Units::ANGSTROM_TO_BOHR;
        let largest = |args: &[&str]| {
            let c = config(args);
            (
                c.base.settings.trust.max.map(|q| q.value()),
                crossing_settings(&c.base.settings)
                    .trust
                    .max
                    .map(|q| q.value()),
            )
        };
        // The default method (RS-I-RFO): the equilibria keep the default, the crossings get
        // the cap.
        assert_eq!(largest(&[]), (None, Some(cap)));
        // A largest trust radius given by -tr holds for both.
        assert_eq!(largest(&["-tr", "0.3"]), (Some(0.3), Some(0.3)));
        // Methods other than RS-I-RFO keep their defaults.
        assert_eq!(largest(&["-opt", "fire"]), (None, None));
    }
}
