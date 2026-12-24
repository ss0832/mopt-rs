//! `run_bde`: bond dissociation energies of a molecule. The molecule and every pair of fragments
//! of a bond are optimized (`optmain`) and analysed (`freqmain`) with the settings of the
//! command line (all options of `optmain`, the calculator, the state, the thermochemistry), and
//! for every bond
//!
//! ```text
//! De      = E(A) + E(B) - E(AB)                       (electronic energies)
//! D0      = De + ZPE(A) + ZPE(B) - ZPE(AB)            (with the zero-point energies)
//! dH(T)   = H(A) + H(B) - H(AB),  dG(T) = G(A) + G(B) - G(AB)
//! ```
//!
//! at the temperature and pressure of the thermochemistry (`-temp`, `-press`, `-freq_corr` as
//! for `freqmain`). The bonds are those of the bond graph (`-bonds all`, the default) or the
//! given pairs (`-bonds 1-2 3-7`); a bond in a ring does not cut the molecule in two and is
//! left out with a note. Bonds whose fragments are the same (by the colour of their bond graphs,
//! with handedness and double-bond configurations) are one line, with the equivalent bonds
//! listed: the energies are those of the same species. A cleavage is given by the charges of
//! the two fragments: the charge of the molecule on either fragment (homolytic for a neutral
//! molecule, both sides for a charged one), and with `-heterolytic` also one pair of electrons
//! more on either fragment (charges +1 and -1 for a neutral molecule). A cleavage that would
//! leave a fragment with fewer than no electrons is left out with a note. A fragment takes the
//! spin of lowest energy (`-fragment_spin ground`, the default: from the lowest spin up by two
//! unpaired electrons while the energy of the optimized fragment goes down; the triplet O atoms
//! of O2), as the definition of a dissociation energy asks for fragments in their ground
//! states; `-fragment_spin lowest` keeps the lowest spin (a singlet or a doublet), about half
//! the cost and the same for the radicals of single bonds. A species that appears in several bonds is
//! computed once. A species whose optimization ended at a saddle point (imaginary modes) is
//! displaced along its imaginary mode and optimized again (by 0.1, 0.3 and 0.5 Angstrom while
//! imaginary modes remain, with the tight criteria and the mode kill of `optmain`), and a
//! species whose bonds changed in its optimization is noted.
//!
//! Files in the run directory (`-o`, `bde_result`): `bde.csv` (one line per bond and cleavage),
//! `species.csv` (every species with its energies and imaginary modes), `bde_report.html` (the
//! tables), `species/` (the optimized structures), and the run directories of the
//! optimizations and analyses.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use super::autots::step_args;
use super::autots_report::STYLE;
use super::autots_static::{color, drawing, principal_axes, radius};
use super::freqmain::{self, FreqmainConfig};
use super::mapper_report_data::json_string;
use super::mapper_settings::SHARED_KEYS;
use super::option::reject_unavailable;
use super::optmain::{self, OptmainConfig};
use super::settings::{settings_json, INPUT_KEY, VERSION_KEY};
use super::spec::{FREQMAIN, OPTMAIN, RUN_BDE};
use crate::core_infra::arg_parser::ParsedArgs;
use crate::core_infra::json::JsonValue;
use crate::core_infra::log::{Level, Logger};
use crate::domain::{MolecularSystem, SpinCharge, Units};
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::io::xyz::{read_xyz_file, write_xyz_file};
use crate::opt::convergence::ConvergenceCriteria;
use crate::opt::mode_kill::ModeKillSettings;
use crate::pes::registry::CalculatorRegistry;
use crate::vib::VibrationalAnalysis;
use crate::workflow::explore::identity::DEFAULT_BOND_SCALE;
use crate::workflow::mapper::channels::{formula, fragment_key, molecules, subsystem};

/// The options of `run_bde` that are not options of `optmain`.
const OWN_KEYS: &[&str] = &["bonds", "heterolytic", "fragment_spin", "output_dir"];

/// The keys of the state of a species, set by `run_bde` for every species.
const STATE_KEYS: [&str; 3] = [
    "electronic_charge",
    "spin_multiplicity",
    "unpaired_electrons",
];

/// The largest number of pairs of electrons unpaired above the lowest spin that
/// `-fragment_spin ground` tries (three take the Cr atom from a singlet to its septet).
const MAX_EXTRA_PAIRS: u32 = 4;

/// The displacements along an imaginary mode of a species that ended at a saddle point, one
/// after the other while imaginary modes remain: the largest displacement of an atom
/// (Angstrom). The larger ones are for soft modes (a torsion of -80 cm^-1), whose gradient
/// after a small displacement is already below the convergence criteria of the optimization.
const SADDLE_DISPLACEMENTS_ANGSTROM: [f64; 3] = [0.1, 0.3, 0.5];

/// How a bond is cut: the charges of the two fragments (the side of the first atom of the bond
/// first).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cleavage {
    /// The charges of the fragments.
    pub charges: [i32; 2],
}

impl Cleavage {
    /// The cleavages of a molecule of `charge`: its charge on either fragment (one cleavage, the
    /// homolytic one, for a neutral molecule), and with `heterolytic` also one pair of electrons
    /// more on either fragment of those (charges +1 and -1 for a neutral molecule).
    pub fn of(charge: i32, heterolytic: bool) -> Vec<Self> {
        let mut firsts = vec![charge, 0];
        if heterolytic {
            firsts.extend([charge + 1, 1, charge - 1, -1]);
        }
        let mut out: Vec<Self> = Vec::new();
        for first in firsts {
            let c = Self {
                charges: [first, charge - first],
            };
            if !out.contains(&c) {
                out.push(c);
            }
        }
        out
    }

    /// Its name in the tables: `homolytic`, `heterolytic (+/-)` (the fragment of the first atom
    /// the cation) and `heterolytic (-/+)` for a neutral molecule, the charges otherwise
    /// (`charges +1/0`).
    pub fn name(self) -> String {
        match self.charges {
            [0, 0] => "homolytic".to_string(),
            [1, -1] => "heterolytic (+/-)".to_string(),
            [-1, 1] => "heterolytic (-/+)".to_string(),
            [a, b] => format!("charges {}/{}", signed(a), signed(b)),
        }
    }
}

/// A charge with its sign (`+1`, `0`, `-2`).
fn signed(q: i32) -> String {
    if q > 0 {
        format!("+{q}")
    } else {
        q.to_string()
    }
}

/// How the spin of a fragment is chosen (`-fragment_spin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragmentSpin {
    /// The lowest spin: a singlet for an even number of electrons, a doublet for an odd one.
    Lowest,
    /// The spin of lowest energy (the default): from the lowest spin up by two unpaired
    /// electrons at a time while the energy of the optimized fragment goes down.
    Ground,
}

impl FragmentSpin {
    /// `lowest` or `ground`.
    pub fn parse(text: &str) -> MoptResult<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "lowest" => Ok(Self::Lowest),
            "ground" => Ok(Self::Ground),
            other => Err(MoptError::parse(format!(
                "-fragment_spin: '{other}' is neither lowest (a singlet or a doublet) nor ground \
                 (the spin of lowest energy)"
            ))),
        }
    }
}

/// The settings of a run.
#[derive(Debug, Clone)]
pub struct BdeConfig {
    /// The molecule (xyz).
    pub input: PathBuf,
    /// The bonds (atoms from 0); `None`: every bond of the bond graph.
    pub bonds: Option<Vec<[usize; 2]>>,
    /// The heterolytic cleavages as well.
    pub heterolytic: bool,
    /// How the spin of a fragment is chosen.
    pub fragment_spin: FragmentSpin,
    /// The run directory.
    pub output_dir: PathBuf,
    /// The settings of `optmain` and `freqmain` given (long names), applied to every species.
    pub settings: BTreeMap<String, JsonValue>,
}

/// The pairs `i-j` (atoms from 1) of `-bonds`, or `None` for `all`.
pub fn parse_bonds(items: &[String]) -> MoptResult<Option<Vec<[usize; 2]>>> {
    if items.is_empty() || (items.len() == 1 && items[0].eq_ignore_ascii_case("all")) {
        return Ok(None);
    }
    let mut out = Vec::new();
    for item in items {
        let bad = || {
            MoptError::parse(format!(
                "-bonds: '{item}' is no bond; give all, or pairs of atoms from 1 as i-j"
            ))
        };
        let (a, b) = item.split_once('-').ok_or_else(bad)?;
        let a: usize = a.trim().parse().map_err(|_| bad())?;
        let b: usize = b.trim().parse().map_err(|_| bad())?;
        if a == 0 || b == 0 || a == b {
            return Err(bad());
        }
        out.push([a.min(b) - 1, a.max(b) - 1]);
    }
    Ok(Some(out))
}

impl BdeConfig {
    /// From the command line.
    pub fn from_args(p: &ParsedArgs) -> MoptResult<Self> {
        reject_unavailable(p, RUN_BDE)?;
        let input = match p.positionals.as_slice() {
            [one] => PathBuf::from(one),
            [] => return Err(MoptError::parse("run_bde needs an input structure (xyz)")),
            _ => {
                return Err(MoptError::parse(
                    "run_bde takes one molecule; give one input file",
                ))
            }
        };
        let bonds = parse_bonds(p.get_list("bonds"))?;
        let mut settings = match settings_json(p, RUN_BDE) {
            JsonValue::Object(m) => m,
            _ => BTreeMap::new(),
        };
        for key in OWN_KEYS.iter().chain(&[INPUT_KEY, VERSION_KEY]) {
            settings.remove(*key);
        }
        let config = Self {
            input,
            bonds,
            heterolytic: p.get_bool("heterolytic", false),
            fragment_spin: FragmentSpin::parse(p.get_str("fragment_spin", "ground"))?,
            output_dir: PathBuf::from(p.get_str("output_dir", "bde_result")),
            settings,
        };
        // Constraints, bias potentials and ONIOM layers name atoms of the molecule; a fragment
        // has other numbers, so they cannot go to every species.
        let naming_atoms: Vec<&str> = config
            .settings
            .keys()
            .map(String::as_str)
            .filter(|k| {
                (SHARED_KEYS.contains(k)
                    && !matches!(*k, "update_projection" | "constraint_method"))
                    || k.starts_with("oniom")
            })
            .collect();
        if !naming_atoms.is_empty() {
            return Err(MoptError::parse(format!(
                "run_bde: {} name atoms of the molecule, and the fragments have other numbers; \
                 run_bde takes no constraints, bias potentials or ONIOM layers (optimize the \
                 species with optmain for those)",
                naming_atoms.join(", ")
            )));
        }
        // The settings are those of optmain: checked here, before anything runs.
        OptmainConfig::from_args(&step_args(
            &subset(&config.settings, OPTMAIN),
            &[&config.input],
            &[],
            &[],
            OPTMAIN,
        )?)?;
        Ok(config)
    }
}

/// The settings of `settings` that `options` know.
fn subset(
    settings: &BTreeMap<String, JsonValue>,
    options: &[super::option::CliOption],
) -> BTreeMap<String, JsonValue> {
    settings
        .iter()
        .filter(|(k, _)| options.iter().any(|o| o.spec.key == k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// A species: the molecule or a fragment, with its state.
#[derive(Debug, Clone)]
struct Species {
    label: String,
    system: MolecularSystem,
    charge: i32,
    multiplicity: u32,
}

/// What the optimization and the analysis of a species gave (Hartree).
#[derive(Debug, Clone, PartialEq)]
pub struct Computed {
    /// Its name in the tables (`AB`, `F1`, ...).
    pub label: String,
    /// Its formula.
    pub formula: String,
    /// Its charge.
    pub charge: i32,
    /// Its spin multiplicity.
    pub multiplicity: u32,
    /// The electronic energy.
    pub energy: f64,
    /// The zero-point energy.
    pub zero_point: f64,
    /// The enthalpy at the temperature of the thermochemistry.
    pub enthalpy: f64,
    /// The Gibbs free energy.
    pub gibbs: f64,
    /// Imaginary modes of the analysis (0 for a minimum).
    pub imaginary: usize,
    /// Whether the optimization converged (a single atom is not optimized).
    pub converged: bool,
    /// The optimized structure.
    pub file: PathBuf,
}

/// One line of `bde.csv`.
#[derive(Debug, Clone, PartialEq)]
pub struct BondEnergy {
    /// The bond (atoms from 0) and the bonds equivalent to it.
    pub bonds: Vec<[usize; 2]>,
    /// The cleavage.
    pub cleavage: Cleavage,
    /// The two fragments (indices into [`BdeResult::species`]).
    pub fragments: [usize; 2],
    /// `De`, `D0`, `dH(T)`, `dG(T)` (Hartree).
    pub values: [f64; 4],
}

/// The result of a run.
#[derive(Debug, Clone, Default)]
pub struct BdeResult {
    /// The run directory.
    pub directory: PathBuf,
    /// Every species; the molecule first.
    pub species: Vec<Computed>,
    /// The bond energies.
    pub bonds: Vec<BondEnergy>,
    /// What was left out and why.
    pub notes: Vec<String>,
}

/// The state of a fragment of `electrons` electrons with `charge`: the lowest spin.
fn lowest_multiplicity(electrons: i64) -> u32 {
    if electrons.rem_euclid(2) == 1 {
        2
    } else {
        1
    }
}

fn electrons_of(system: &MolecularSystem, atoms: &[usize], charge: i32) -> i64 {
    atoms
        .iter()
        .map(|&i| i64::from(system.elements[i].atomic_number()))
        .sum::<i64>()
        - i64::from(charge)
}

/// The settings of the state of `s` for `optmain` and `freqmain`.
fn state_of(s: &Species) -> [(&'static str, JsonValue); 2] {
    [
        ("electronic_charge", JsonValue::Number(f64::from(s.charge))),
        (
            "spin_multiplicity",
            JsonValue::Number(f64::from(s.multiplicity)),
        ),
    ]
}

/// A species optimized, or a single atom as it is.
struct Optimized {
    file: PathBuf,
    converged: bool,
    /// The electronic energy of the optimized structure (`None` for a single atom).
    energy: Option<f64>,
}

/// The way `run_bde` runs `optmain` and `freqmain`.
struct Runner<'a> {
    settings: &'a BTreeMap<String, JsonValue>,
    dir: &'a Path,
    console: Option<Level>,
    registry: &'a CalculatorRegistry,
    log: &'a Logger,
}

impl Runner<'_> {
    /// Optimize `s` (a single atom is not optimized); its structures go to `species/`. Away from
    /// a saddle point (`leave_saddle`) the optimization takes the tight criteria and kills
    /// the modes of imaginary frequency it ends with (`-tcc`, `-mode_kill`): a soft mode is
    /// otherwise within the criteria near the saddle point again.
    fn optimize(&self, s: &Species, leave_saddle: bool) -> MoptResult<Optimized> {
        let species_dir = self.dir.join("species");
        std::fs::create_dir_all(&species_dir)?;
        let start = species_dir.join(format!("{}_start.xyz", s.label));
        write_xyz_file(&start, &s.system, None)?;
        if s.system.n_atoms() == 1 {
            return Ok(Optimized {
                file: start,
                converged: true,
                energy: None,
            });
        }
        let args = step_args(
            &subset(self.settings, OPTMAIN),
            &[&start],
            &state_of(s),
            &STATE_KEYS,
            OPTMAIN,
        )?;
        let mut config = OptmainConfig::from_args(&args)?;
        config.frequency_analysis = false;
        if leave_saddle {
            let tight = ConvergenceCriteria::TIGHT;
            let c = &mut config.settings.criteria;
            if tight.max_force.value() < c.max_force.value() {
                c.max_force = tight.max_force;
            }
            if tight.rms_force.value() < c.rms_force.value() {
                c.rms_force = tight.rms_force;
            }
            if tight.max_displacement.value() < c.max_displacement.value() {
                c.max_displacement = tight.max_displacement;
            }
            if tight.rms_displacement.value() < c.rms_displacement.value() {
                c.rms_displacement = tight.rms_displacement;
            }
            if config.settings.mode_kill.is_none() {
                config.settings.mode_kill = Some(ModeKillSettings::default());
            }
        }
        let run = optmain::run_with(&config, self.dir, self.console, self.registry)?
            .into_iter()
            .next()
            .ok_or_else(|| MoptError::calc(format!("run_bde: {} gave no result", s.label)))?;
        if run.interrupted {
            return Err(MoptError::Interrupted(format!(
                "run_bde: the optimization of {} was stopped",
                s.label
            )));
        }
        let file = species_dir.join(format!("{}.xyz", s.label));
        std::fs::copy(&run.optimized, &file)?;
        Ok(Optimized {
            file,
            converged: run.converged,
            energy: run.summary.as_ref().map(|j| j.energy.value()),
        })
    }

    /// The vibrational analysis and thermochemistry of `s` at the structure of `file`.
    fn analyse(&self, s: &Species, file: &Path) -> MoptResult<(Computed, VibrationalAnalysis)> {
        let args = step_args(
            &subset(self.settings, FREQMAIN),
            &[file],
            &state_of(s),
            &STATE_KEYS,
            FREQMAIN,
        )?;
        let config = FreqmainConfig::from_args(&args)?;
        let analysis = freqmain::run_with(&config, self.dir, self.console, self.registry)?
            .into_iter()
            .next()
            .and_then(|r| r.analysis)
            .ok_or_else(|| {
                MoptError::calc(format!(
                    "run_bde: the vibrational analysis of {} gave no thermochemistry",
                    s.label
                ))
            })?;
        let t = &analysis.thermo;
        let all: Vec<usize> = (0..s.system.n_atoms()).collect();
        // `+ 0.0`: a zero of a single atom is written as 0, not -0.
        let computed = Computed {
            label: s.label.clone(),
            formula: formula(&s.system, &all),
            charge: s.charge,
            multiplicity: s.multiplicity,
            energy: t.electronic_energy + 0.0,
            zero_point: t.zero_point_energy + 0.0,
            enthalpy: t.enthalpy.total + 0.0,
            gibbs: t.gibbs.total + 0.0,
            imaginary: t.imaginary,
            converged: true,
            file: file.to_path_buf(),
        };
        Ok((computed, analysis))
    }

    /// `s` optimized, with the energy that chooses its spin; a single atom is analysed at once
    /// (its energy is that of its analysis).
    fn trial(&self, s: Species) -> MoptResult<Trial> {
        let optimized = self.optimize(&s, false)?;
        if let Some(energy) = optimized.energy {
            return Ok(Trial {
                species: s,
                optimized,
                energy,
                analysed: None,
            });
        }
        let analysed = self.analyse(&s, &optimized.file)?;
        Ok(Trial {
            energy: analysed.0.energy,
            species: s,
            optimized,
            analysed: Some(analysed),
        })
    }

    /// Optimize and analyse `s`: with `search_spin` in the spin of lowest energy, from a saddle
    /// point displaced along its imaginary mode and optimized again. What was done and found
    /// goes to `notes`.
    fn compute(
        &self,
        s: &Species,
        search_spin: bool,
        notes: &mut Vec<String>,
    ) -> MoptResult<Computed> {
        let all: Vec<usize> = (0..s.system.n_atoms()).collect();
        let name = format!("{} ({})", s.label, formula(&s.system, &all));
        let lowest = self.trial(s.clone())?;
        let lowest_energy = lowest.energy;
        let mut best = lowest;
        if search_spin {
            let electrons = electrons_of(&s.system, &all, s.charge);
            let mut m = s.multiplicity + 2;
            while i64::from(m) - 1 <= electrons && m <= s.multiplicity + 2 * MAX_EXTRA_PAIRS {
                let higher = Species {
                    label: format!("{}_m{m}", s.label),
                    multiplicity: m,
                    ..s.clone()
                };
                match self.trial(higher) {
                    Ok(t) if t.energy < best.energy => best = t,
                    Ok(_) => break,
                    Err(e @ MoptError::Interrupted(_)) => return Err(e),
                    // A spin the calculator cannot take (5 electrons of N in 4 orbitals with
                    // multiplicity 6): the search ends there, said in the log. Any other
                    // failure (an SCF that does not converge) ends it too, with a note.
                    Err(e @ MoptError::Config(_)) => {
                        self.log.info(&format!(
                            "run_bde: {name} with multiplicity {m}: {e}; no higher spin is tried."
                        ));
                        break;
                    }
                    Err(e) => {
                        notes.push(format!(
                            "{name} with multiplicity {m} failed ({e}); the spins from it up were \
                             not tried, and the spin of lowest energy among those below is taken"
                        ));
                        break;
                    }
                }
                m += 2;
            }
            if best.species.multiplicity != s.multiplicity {
                notes.push(format!(
                    "{name} is taken with multiplicity {}, {:.2} kcal/mol below multiplicity {} \
                     (-fragment_spin ground)",
                    best.species.multiplicity,
                    (lowest_energy - best.energy) * Units::HARTREE_TO_KCAL_MOL,
                    s.multiplicity
                ));
            }
        }
        let Trial {
            species,
            optimized,
            analysed,
            ..
        } = best;
        let (mut computed, mut analysis) = match analysed {
            Some(a) => a,
            None => self.analyse(&species, &optimized.file)?,
        };
        computed.converged = optimized.converged;
        if species.system.n_atoms() > 1 {
            let (saddle_modes, saddle_energy) = (computed.imaginary, computed.energy);
            let mut largest = 0.0;
            for (attempt, &amplitude) in SADDLE_DISPLACEMENTS_ANGSTROM.iter().enumerate() {
                if computed.imaginary == 0 {
                    break;
                }
                let Some(displaced) =
                    displaced_along_imaginary(&species, &computed.file, &analysis, amplitude)?
                else {
                    break;
                };
                largest = amplitude;
                let again = Species {
                    label: format!("{}_d{}", s.label, attempt + 1),
                    system: displaced,
                    ..species.clone()
                };
                let tried = self
                    .optimize(&again, true)
                    .and_then(|o| self.analyse(&again, &o.file).map(|ca| (o, ca)));
                let (optimized, (c, a)) = match tried {
                    Ok(x) => x,
                    Err(e @ MoptError::Interrupted(_)) => return Err(e),
                    Err(e) => {
                        notes.push(format!(
                            "{name}: the optimization displaced by {amplitude} Angstrom from \
                             its saddle point failed ({e}); the structure before is kept"
                        ));
                        break;
                    }
                };
                // A structure no lower: the next displacement is larger, from the same one.
                if c.energy < computed.energy - 1e-7 {
                    computed = Computed {
                        converged: optimized.converged,
                        ..c
                    };
                    analysis = a;
                }
            }
            if largest > 0.0 {
                notes.push(if computed.energy < saddle_energy - 1e-7 {
                    format!(
                        "{name} ended at a saddle point ({saddle_modes} imaginary mode(s)); \
                         displaced along its imaginary mode (up to {largest} Angstrom) and \
                         optimized again, it is {:.2} kcal/mol lower with {} imaginary mode(s)",
                        (saddle_energy - computed.energy) * Units::HARTREE_TO_KCAL_MOL,
                        computed.imaginary
                    )
                } else {
                    format!(
                        "{name} ended at a saddle point ({saddle_modes} imaginary mode(s)); \
                         displacements along its imaginary mode up to {largest} Angstrom gave \
                         no lower structure"
                    )
                });
            }
            if !same_bonds(&s.system, &computed.file, &species)? {
                notes.push(format!(
                    "the bonds of {name} changed in its optimization: its energies are those of \
                     another species"
                ));
            }
        }
        computed.label = s.label.clone();
        Ok(computed)
    }
}

/// A species tried for its spin.
struct Trial {
    species: Species,
    optimized: Optimized,
    energy: f64,
    analysed: Option<(Computed, VibrationalAnalysis)>,
}

/// The structure of `file` (a structure of `s`) displaced along the first imaginary mode of
/// `analysis`, the largest displacement of an atom `amplitude` (Angstrom); `None` without an
/// imaginary mode.
fn displaced_along_imaginary(
    s: &Species,
    file: &Path,
    analysis: &VibrationalAnalysis,
    amplitude: f64,
) -> MoptResult<Option<MolecularSystem>> {
    let modes = &analysis.modes;
    let Some(k) = modes.wavenumbers.iter().position(|&w| w < 0.0) else {
        return Ok(None);
    };
    let system = read_xyz_file(
        file,
        SpinCharge {
            charge: s.charge,
            multiplicity: s.multiplicity,
        },
        None,
    )?;
    let mode = &modes.displacements[k];
    let n = system.n_atoms();
    if mode.nrows() != 3 * n {
        return Ok(None);
    }
    let largest = (0..n)
        .map(|a| (0..3).map(|c| mode[3 * a + c].powi(2)).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max);
    if largest <= 0.0 || !largest.is_finite() {
        return Ok(None);
    }
    let scale = amplitude * Units::ANGSTROM_TO_BOHR / largest;
    let start = system.coords_flat_bohr();
    let flat = faer::Col::from_fn(3 * n, |i| start[i] + scale * mode[i]);
    Ok(Some(system.with_flat_coords_bohr(&flat)?))
}

/// Whether the structure of `file` (a structure of `s`) has the bonds of `start`.
fn same_bonds(start: &MolecularSystem, file: &Path, s: &Species) -> MoptResult<bool> {
    let end = read_xyz_file(
        file,
        SpinCharge {
            charge: s.charge,
            multiplicity: s.multiplicity,
        },
        None,
    )?;
    let pairs = |m: &MolecularSystem| {
        let mut p = crate::opt::enhance::geodesic_step::bonded_pairs(m, DEFAULT_BOND_SCALE);
        p.sort_unstable();
        p
    };
    Ok(pairs(start) == pairs(&end))
}

/// The bonds of the run: those given, or every bond of the bond graph.
fn bonds_of(
    system: &MolecularSystem,
    given: &Option<Vec<[usize; 2]>>,
) -> MoptResult<Vec<[usize; 2]>> {
    let graph: Vec<[usize; 2]> =
        crate::opt::enhance::geodesic_step::bonded_pairs(system, DEFAULT_BOND_SCALE)
            .into_iter()
            .map(|(a, b)| [a, b])
            .collect();
    match given {
        None => Ok(graph),
        Some(list) => {
            for b in list {
                if b[1] >= system.n_atoms() {
                    return Err(MoptError::parse(format!(
                        "-bonds {}-{}: the molecule has {} atoms",
                        b[0] + 1,
                        b[1] + 1,
                        system.n_atoms()
                    )));
                }
                if !graph.contains(b) {
                    return Err(MoptError::parse(format!(
                        "-bonds {}-{}: the atoms are not bonded (bonds within {DEFAULT_BOND_SCALE} \
                         times the sum of the covalent radii)",
                        b[0] + 1,
                        b[1] + 1
                    )));
                }
            }
            Ok(list.clone())
        }
    }
}

/// The two fragments of `system` without the bond `bond` (atoms of the side of the first atom
/// first), or `None` where the bond lies in a ring.
fn cut(system: &MolecularSystem, bond: [usize; 2]) -> MoptResult<Option<[Vec<usize>; 2]>> {
    // The structure with the two atoms of the bond moved apart beyond any bond is not needed:
    // the parts of the bond graph without that one bond are found directly.
    let pairs = crate::opt::enhance::geodesic_step::bonded_pairs(system, DEFAULT_BOND_SCALE);
    let n = system.n_atoms();
    let mut side = vec![usize::MAX; n];
    let mut stack = vec![bond[0]];
    side[bond[0]] = 0;
    while let Some(i) = stack.pop() {
        for &(a, b) in &pairs {
            if [a, b] == bond {
                continue;
            }
            let j = if a == i {
                b
            } else if b == i {
                a
            } else {
                continue;
            };
            if side[j] == usize::MAX {
                side[j] = 0;
                stack.push(j);
            }
        }
    }
    if side[bond[1]] == 0 {
        return Ok(None);
    }
    let first: Vec<usize> = (0..n).filter(|&i| side[i] == 0).collect();
    let second: Vec<usize> = (0..n).filter(|&i| side[i] != 0).collect();
    Ok(Some([first, second]))
}

/// The species and the lines of a run, before anything is computed.
struct Plan {
    /// The molecule (`AB`), then the fragments (`F1`, ...), each species once, in the lowest
    /// spin.
    species: Vec<Species>,
    /// The lines of `bde.csv`, in the order of the bonds and cleavages, without values.
    lines: Vec<BondEnergy>,
    /// The bonds and cleavages left out.
    notes: Vec<String>,
}

/// Cut every bond of `bonds` of `molecule` (of `charge` and `multiplicity`) in every way of
/// `cleavages`. A fragment is a species by the colour of its bond graph and its charge; two
/// cuts that give the same pair of species are one line.
fn plan(
    molecule: &MolecularSystem,
    charge: i32,
    multiplicity: u32,
    bonds: &[[usize; 2]],
    cleavages: &[Cleavage],
) -> MoptResult<Plan> {
    // A molecule of several parts to begin with: the parts not joined to the first atom of a
    // bond are not one fragment with the second atom.
    if molecules(molecule, DEFAULT_BOND_SCALE).len() > 1 {
        return Err(MoptError::config(
            "run_bde: the input is not one molecule (its bond graph has several parts)",
        ));
    }
    let mut species: Vec<Species> = vec![Species {
        label: "AB".to_string(),
        system: molecule.clone(),
        charge,
        multiplicity,
    }];
    let mut notes = Vec::new();
    let mut keys: BTreeMap<(u64, i32), usize> = BTreeMap::new();
    let mut lines: Vec<BondEnergy> = Vec::new();
    // The cleavages left out: the fragment that would have fewer than no electrons (formula
    // and charge), with the bonds.
    let mut impossible: Vec<((String, i32), Vec<[usize; 2]>)> = Vec::new();
    for &bond in bonds {
        let Some(parts) = cut(molecule, bond)? else {
            notes.push(format!(
                "the bond {} lies in a ring: cutting it leaves one molecule (left out)",
                bond_list(molecule, &[bond])
            ));
            continue;
        };
        for &cleavage in cleavages {
            let electrons = [0, 1].map(|k| electrons_of(molecule, &parts[k], cleavage.charges[k]));
            if let Some(k) = electrons.iter().position(|&e| e < 0) {
                let fragment = (formula(molecule, &parts[k]), cleavage.charges[k]);
                match impossible.iter_mut().find(|(f, _)| *f == fragment) {
                    Some((_, list)) => list.push(bond),
                    None => impossible.push((fragment, vec![bond])),
                }
                continue;
            }
            let mut ids = [0usize; 2];
            for (k, id) in ids.iter_mut().enumerate() {
                let q = cleavage.charges[k];
                let m = lowest_multiplicity(electrons[k]);
                let system = subsystem(molecule, &parts[k], q, m)?;
                let key = (fragment_key(&system, DEFAULT_BOND_SCALE, false), q);
                *id = *keys.entry(key).or_insert_with(|| {
                    let id = species.len();
                    species.push(Species {
                        label: format!("F{id}"),
                        system,
                        charge: q,
                        multiplicity: m,
                    });
                    id
                });
            }
            let same = |l: &BondEnergy| l.fragments == ids || l.fragments == [ids[1], ids[0]];
            match lines.iter_mut().find(|l| same(l)) {
                Some(line) => {
                    if !line.bonds.contains(&bond) {
                        line.bonds.push(bond);
                    }
                }
                None => lines.push(BondEnergy {
                    bonds: vec![bond],
                    cleavage,
                    fragments: ids,
                    values: [f64::NAN; 4],
                }),
            }
        }
    }
    for ((fragment, q), list) in impossible {
        notes.push(format!(
            "{fragment} with charge {} would have fewer than no electrons: that cleavage of {} \
             is left out",
            signed(q),
            bond_list(molecule, &list)
        ));
    }
    Ok(Plan {
        species,
        lines,
        notes,
    })
}

/// Run `config` under `base`.
pub fn run_with(
    config: &BdeConfig,
    base: &Path,
    console: Option<Level>,
    registry: &CalculatorRegistry,
) -> MoptResult<BdeResult> {
    let dir = base.join(&config.output_dir);
    std::fs::create_dir_all(&dir)?;
    let log = console.map_or_else(Logger::silent, Logger::console);
    log.add_file(dir.join("mopt.log"), Level::Info)?;
    let state = crate::io::xyz::state_of_xyz_file(&config.input)
        .ok()
        .flatten()
        .map_or((0, 1), |(q, m)| (q as i32, m.max(1) as u32));
    let as_int = |key: &str| {
        config.settings.get(key).and_then(|v| match v {
            JsonValue::String(s) => s.trim().parse::<i64>().ok(),
            JsonValue::Number(x) => Some(*x as i64),
            _ => None,
        })
    };
    let charge = as_int("electronic_charge").map_or(state.0, |c| c as i32);
    // `-spin` (the multiplicity), else `-unpaired` (the unpaired electrons), else the file.
    let multiplicity = as_int("spin_multiplicity")
        .map(|m| m.max(1) as u32)
        .or_else(|| as_int("unpaired_electrons").map(|u| u.max(0) as u32 + 1))
        .unwrap_or(state.1);
    let molecule = read_xyz_file(
        &config.input,
        SpinCharge {
            charge,
            multiplicity,
        },
        None,
    )
    .context(config.input.display())?;
    let mut result = BdeResult {
        directory: dir.clone(),
        ..BdeResult::default()
    };
    let bonds = bonds_of(&molecule, &config.bonds)?;
    log.info(&format!(
        "run_bde: {} bond(s) of {} (charge {charge}, multiplicity {multiplicity}).",
        bonds.len(),
        formula(&molecule, &(0..molecule.n_atoms()).collect::<Vec<_>>())
    ));
    let plan = plan(
        &molecule,
        charge,
        multiplicity,
        &bonds,
        &Cleavage::of(charge, config.heterolytic),
    )?;
    let species = plan.species;
    let lines = plan.lines;
    result.notes = plan.notes;
    // Every species once.
    let runner = Runner {
        settings: &config.settings,
        dir: &dir,
        console,
        registry,
        log: &log,
    };
    for (k, s) in species.iter().enumerate() {
        log.info(&format!(
            "run_bde: species {} of {}: {} (charge {}, multiplicity {}).",
            k + 1,
            species.len(),
            s.label,
            s.charge,
            s.multiplicity
        ));
        let search_spin = k > 0 && config.fragment_spin == FragmentSpin::Ground;
        let c = runner.compute(s, search_spin, &mut result.notes)?;
        if c.imaginary > 0 {
            result.notes.push(format!(
                "{} ({}) has {} imaginary mode(s): it is no minimum, and its energies are those of \
                 the structure the optimization ended at",
                c.label, c.formula, c.imaginary
            ));
        }
        if !c.converged {
            result
                .notes
                .push(format!("the optimization of {} did not converge", c.label));
        }
        result.species.push(c);
    }
    let parent = result.species[0].clone();
    for mut line in lines {
        let [a, b] = line.fragments;
        let (fa, fb) = (&result.species[a], &result.species[b]);
        let de = fa.energy + fb.energy - parent.energy;
        let d0 = de + fa.zero_point + fb.zero_point - parent.zero_point;
        let dh = fa.enthalpy + fb.enthalpy - parent.enthalpy;
        let dg = fa.gibbs + fb.gibbs - parent.gibbs;
        line.values = [de, d0, dh, dg];
        result.bonds.push(line);
    }
    write_files(&result, &molecule, &dir)?;
    for line in &result.bonds {
        log.info(&format!(
            "run_bde: {} {}: De {:.2}, D0 {:.2}, dH {:.2}, dG {:.2} kcal/mol.",
            bond_text(&molecule, &line.bonds),
            line.cleavage.name(),
            line.values[0] * Units::HARTREE_TO_KCAL_MOL,
            line.values[1] * Units::HARTREE_TO_KCAL_MOL,
            line.values[2] * Units::HARTREE_TO_KCAL_MOL,
            line.values[3] * Units::HARTREE_TO_KCAL_MOL
        ));
    }
    for note in &result.notes {
        log.warn(&format!("run_bde: {note}."));
    }
    Ok(result)
}

/// A bond as `C1-H2`.
fn bond_name(m: &MolecularSystem, b: [usize; 2]) -> String {
    format!(
        "{}{}-{}{}",
        m.elements[b[0]].symbol(),
        b[0] + 1,
        m.elements[b[1]].symbol(),
        b[1] + 1
    )
}

/// The bonds as `C1-H2 C1-H3 C1-H4`.
fn bond_list(m: &MolecularSystem, bonds: &[[usize; 2]]) -> String {
    bonds
        .iter()
        .map(|&b| bond_name(m, b))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The bonds as `C1-H2 (C1-H3 C1-H4)`: the first, and those equivalent to it.
fn bond_text(m: &MolecularSystem, bonds: &[[usize; 2]]) -> String {
    match bonds {
        [] => String::new(),
        [first] => bond_name(m, *first),
        [first, rest @ ..] => format!("{} ({})", bond_name(m, *first), bond_list(m, rest)),
    }
}

fn write_files(r: &BdeResult, m: &MolecularSystem, dir: &Path) -> MoptResult<()> {
    let kcal = Units::HARTREE_TO_KCAL_MOL;
    let mut csv = String::from(
        "bond,equivalent_bonds,cleavage,fragment_1,formula_1,charge_1,multiplicity_1,fragment_2,\
         formula_2,charge_2,multiplicity_2,De_kcal_mol,D0_kcal_mol,dH_kcal_mol,dG_kcal_mol\n",
    );
    for line in &r.bonds {
        let (a, b) = (&r.species[line.fragments[0]], &r.species[line.fragments[1]]);
        let _ = writeln!(
            csv,
            "{},{},{},{},{},{},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4}",
            bond_list(m, &line.bonds[..1]),
            bond_list(m, &line.bonds[1..]),
            line.cleavage.name(),
            a.label,
            a.formula,
            a.charge,
            a.multiplicity,
            b.label,
            b.formula,
            b.charge,
            b.multiplicity,
            line.values[0] * kcal,
            line.values[1] * kcal,
            line.values[2] * kcal,
            line.values[3] * kcal
        );
    }
    std::fs::write(dir.join("bde.csv"), csv)?;
    let mut species = String::from(
        "species,formula,charge,multiplicity,energy_hartree,zero_point_hartree,enthalpy_hartree,\
         gibbs_hartree,imaginary_modes,converged,file\n",
    );
    for s in &r.species {
        let _ = writeln!(
            species,
            "{},{},{},{},{:.10},{:.10},{:.10},{:.10},{},{},{}",
            s.label,
            s.formula,
            s.charge,
            s.multiplicity,
            s.energy,
            s.zero_point,
            s.enthalpy,
            s.gibbs,
            s.imaginary,
            s.converged,
            s.file.strip_prefix(dir).unwrap_or(&s.file).display()
        );
    }
    std::fs::write(dir.join("species.csv"), species)?;
    std::fs::write(dir.join("bde_report.html"), report(r, m))?;
    Ok(())
}

fn escape(s: &str) -> String {
    super::autots_report::escape(s)
}

/// The script of the page: the molecule, whose bonds show their energies when they are clicked.
const PAGE_SCRIPT: &str = include_str!("bde_page.js");
/// What the page has beyond the style of the other reports ([`STYLE`]).
const PAGE_STYLE: &str = ".pick { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
.pick .viewer { flex: 2 1 360px; width: auto; }
#bde-panel { flex: 1 1 240px; min-width: 220px; }
#bde-panel h3 { margin-top: 0; } #bde-panel p { margin: 6px 0; }
tr.chosen { background: var(--accent-soft); }
.bar { height: 8px; min-width: 2px; border-radius: 4px; background: var(--accent); }
td:has(> .bar) { min-width: 120px; }
button[data-bond] { font: inherit; padding: 1px 9px; border: 0; border-radius: 999px; background: var(--accent-soft); color: var(--accent); cursor: pointer; }
button[data-bond]:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
";

/// The bonds of a line as buttons that show them in the molecule.
fn bond_buttons(m: &MolecularSystem, bonds: &[[usize; 2]]) -> String {
    let button = |b: &[usize; 2]| {
        format!(
            "<button type=button data-bond=\"{}-{}\">{}</button>",
            b[0],
            b[1],
            escape(&bond_name(m, *b))
        )
    };
    match bonds {
        [] => String::new(),
        [first] => button(first),
        [first, rest @ ..] => {
            let rest: Vec<String> = rest.iter().map(button).collect();
            format!("{} ({})", button(first), rest.join(" "))
        }
    }
}

/// What the script of the page draws and shows: the atoms of `m` (`[symbol, x, y, z, colour,
/// radius]`, Angstrom), its bonds, the axes it is seen along first, and the lines of the table
/// (kcal/mol).
fn page_data(r: &BdeResult, m: &MolecularSystem) -> String {
    let kcal = Units::HARTREE_TO_KCAL_MOL;
    let points: Vec<[f64; 3]> = m
        .positions()
        .iter()
        .map(|p| p.value().map(|v| v * Units::BOHR_TO_ANGSTROM))
        .collect();
    let n = points.len().max(1) as f64;
    let centre = [0, 1, 2].map(|k| points.iter().map(|p| p[k]).sum::<f64>() / n);
    let [x, y, _] = principal_axes(&points, centre);
    // The third axis makes them right-handed: the picture is not the mirror image.
    let z = [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ];
    let joined = |items: Vec<String>| items.join(",");
    let atoms = points
        .iter()
        .zip(&m.elements)
        .map(|(p, e)| {
            let s = e.symbol();
            format!(
                "[{},{:.5},{:.5},{:.5},\"{}\",{:.3}]",
                json_string(s),
                p[0],
                p[1],
                p[2],
                color(s),
                radius(s)
            )
        })
        .collect();
    let pair = |b: &[usize; 2]| format!("[{},{}]", b[0], b[1]);
    // The bonds of the table are there even where the optimized structure would not show one.
    let mut all: Vec<[usize; 2]> =
        crate::opt::enhance::geodesic_step::bonded_pairs(m, DEFAULT_BOND_SCALE)
            .into_iter()
            .map(|(a, b)| [a.min(b), a.max(b)])
            .collect();
    for b in r.bonds.iter().flat_map(|l| &l.bonds) {
        let b = [b[0].min(b[1]), b[0].max(b[1])];
        if !all.contains(&b) {
            all.push(b);
        }
    }
    let lines = r
        .bonds
        .iter()
        .map(|l| {
            let fragment = |k: usize| {
                let s = &r.species[l.fragments[k]];
                json_string(&format!(
                    "{} ({}{})",
                    s.formula,
                    charge_text(s.charge),
                    s.multiplicity
                ))
            };
            let value = |v: &f64| {
                if v.is_finite() {
                    format!("{:.4}", v * kcal)
                } else {
                    "null".to_string()
                }
            };
            format!(
                "{{\"bonds\":[{}],\"cleavage\":{},\"fragments\":[{},{}],\"values\":[{}]}}",
                joined(l.bonds.iter().map(pair).collect()),
                json_string(&l.cleavage.name()),
                fragment(0),
                fragment(1),
                joined(l.values.iter().map(value).collect())
            )
        })
        .collect();
    let axes = [x, y, z]
        .iter()
        .flatten()
        .map(|v| format!("{v:.6}"))
        .collect();
    format!(
        "{{\"atoms\":[{}],\"bonds\":[{}],\"axes\":[{}],\"lines\":[{}]}}",
        joined(atoms),
        joined(all.iter().map(pair).collect()),
        joined(axes),
        joined(lines)
    )
}

/// The page of the run: the molecule, the bond energies and the species.
fn report(r: &BdeResult, m: &MolecularSystem) -> String {
    let kcal = Units::HARTREE_TO_KCAL_MOL;
    let mut rows = String::new();
    let largest = r
        .bonds
        .iter()
        .map(|l| l.values[0].abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    for (k, line) in r.bonds.iter().enumerate() {
        let (a, b) = (&r.species[line.fragments[0]], &r.species[line.fragments[1]]);
        let width = 100.0 * line.values[0].abs() / largest;
        let _ = write!(
            rows,
            "<tr data-line=\"{k}\"><td>{}</td><td>{}</td><td>{} + {}</td><td class=num>{:.2}</td><td class=num>{:.2}</td>\
             <td class=num>{:.2}</td><td class=num>{:.2}</td><td><div class=bar style=\"width:{width:.1}%\">\
             </div></td></tr>",
            bond_buttons(m, &line.bonds),
            line.cleavage.name(),
            escape(&format!("{} ({}{})", a.formula, charge_text(a.charge), a.multiplicity)),
            escape(&format!("{} ({}{})", b.formula, charge_text(b.charge), b.multiplicity)),
            line.values[0] * kcal,
            line.values[1] * kcal,
            line.values[2] * kcal,
            line.values[3] * kcal
        );
    }
    let mut species = String::new();
    for s in &r.species {
        let _ = write!(
            species,
            "<tr><td>{}</td><td>{}</td><td class=num>{}</td><td class=num>{}</td><td class=num>{:.8}</td>\
             <td class=num>{:.4}</td><td class=num>{}</td></tr>",
            s.label,
            escape(&s.formula),
            s.charge,
            s.multiplicity,
            s.energy,
            s.zero_point * kcal,
            s.imaginary
        );
    }
    let notes: String = r
        .notes
        .iter()
        .map(|n| format!("<li>{}</li>", escape(n)))
        .collect();
    // The molecule as it was optimized; its input where that file cannot be read.
    let optimized = r.species.first().and_then(|s| {
        read_xyz_file(&s.file, SpinCharge::default(), None)
            .ok()
            .filter(|o| o.elements == m.elements)
    });
    let shown = optimized.as_ref().unwrap_or(m);
    let data = page_data(r, shown).replace('<', super::autots_report::JSON_LESS_THAN);
    let still = r
        .species
        .first()
        .and_then(|s| std::fs::read_to_string(&s.file).ok())
        .map(|xyz| drawing(&xyz))
        .unwrap_or_default();
    let notes = if notes.is_empty() {
        String::new()
    } else {
        format!("<h3>Notes</h3><ul>{notes}</ul>")
    };
    format!(
        r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>run_bde {name}</title>
<style>{style}{own}</style>
</head>
<body>
<header class="topbar glass"><div class="topbar-inner">
<div class="brand">run_bde · {name}</div>
<nav aria-label="Sections"><a href="#molecule">Molecule</a><a href="#bonds">Bonds</a><a href="#species">Species</a></nav>
<div class="seg" role="group" aria-label="Theme"><button type="button" data-theme-choice="auto">Auto</button><button type="button" data-theme-choice="light">Light</button><button type="button" data-theme-choice="dark">Dark</button></div>
</div></header>
<main>
<div class="hero">
<h1>Bond dissociation energies · {name}</h1>
<p>mopt-rs {version} · {count} line(s) of bonds · kcal/mol</p>
</div>
<section class="card glass" id="molecule"><h2>Molecule</h2>
<div class="pick"><div class="viewer"><canvas id="bde-view" role="img" aria-label="The molecule; its bonds are listed in the table below"></canvas><noscript>{still}</noscript></div><div id="bde-panel" aria-live="polite"></div></div>
<p class="note">Drag to turn the molecule, use the wheel for the size, click a bond for its energies. Faint bonds have none.</p></section>
<section class="card glass" id="bonds"><h2>Bonds</h2>
<div class="table-wrap"><table><thead><tr><th>Bond</th><th>Cleavage</th><th>Fragments (charge, multiplicity)</th><th>De</th><th>D0</th><th>dH</th><th>dG</th><th></th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="note">De: electronic energies; D0: with the zero-point energies; dH and dG: at the temperature and pressure of the thermochemistry. Equivalent bonds (the same fragments) are one line.</p></section>
<section class="card glass" id="species"><h2>Species</h2>
<div class="table-wrap"><table><thead><tr><th></th><th>Formula</th><th>Charge</th><th>Multiplicity</th><th>E (Hartree)</th><th>ZPE (kcal/mol)</th><th>Imaginary modes</th></tr></thead><tbody>{species}</tbody></table></div>{notes}</section>
</main>
<script type="application/json" id="bde-data">{data}</script>
<script>{PAGE_SCRIPT}</script>
</body>
</html>
"##,
        name = escape(r.species.first().map_or("", |s| s.formula.as_str())),
        style = STYLE,
        own = PAGE_STYLE,
        version = crate::VERSION,
        count = r.bonds.len(),
    )
}

fn charge_text(q: i32) -> String {
    match q {
        0 => String::new(),
        q if q > 0 => format!("+{q}, "),
        q => format!("{q}, "),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::{positions, Angstrom, Element};

    fn ethanol() -> MolecularSystem {
        let symbols = ["C", "C", "O", "H", "H", "H", "H", "H", "H"];
        let xyz = [
            [-1.168, -0.400, 0.000],
            [0.214, 0.230, 0.000],
            [1.204, -0.795, 0.000],
            [-1.938, 0.375, 0.000],
            [-1.300, -1.032, 0.882],
            [-1.300, -1.032, -0.882],
            [0.346, 0.865, 0.880],
            [0.346, 0.865, -0.880],
            [2.069, -0.373, 0.000],
        ];
        MolecularSystem::new(
            symbols
                .iter()
                .map(|s| Element::parse_token(s).unwrap())
                .collect(),
            &positions::<Angstrom>(&xyz),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }

    #[test]
    fn bonds_are_given_or_taken_from_the_graph_and_cut_into_two_fragments() {
        assert_eq!(parse_bonds(&["all".to_string()]).unwrap(), None);
        assert_eq!(
            parse_bonds(&["2-1".to_string(), "3-9".to_string()]).unwrap(),
            Some(vec![[0, 1], [2, 8]])
        );
        assert!(parse_bonds(&["1-1".to_string()]).is_err());
        assert!(parse_bonds(&["x".to_string()]).is_err());
        let m = ethanol();
        let all = bonds_of(&m, &None).unwrap();
        assert_eq!(all.len(), 8, "{all:?}");
        // Not bonded, or no such atom.
        assert!(bonds_of(&m, &Some(vec![[0, 2]])).is_err());
        assert!(bonds_of(&m, &Some(vec![[0, 20]])).is_err());
        // The C-C bond: CH3 and CH2OH.
        let [a, b] = cut(&m, [0, 1]).unwrap().unwrap();
        assert_eq!((a, b), (vec![0, 3, 4, 5], vec![1, 2, 6, 7, 8]));
        assert_eq!(lowest_multiplicity(electrons_of(&m, &[0, 3, 4, 5], 0)), 2);
        assert_eq!(lowest_multiplicity(electrons_of(&m, &[0, 3, 4, 5], 1)), 1);
    }

    #[test]
    fn a_ring_bond_does_not_cut_a_molecule() {
        // Cyclopropane's C-C bonds lie in its ring.
        let symbols = ["C", "C", "C", "H", "H", "H", "H", "H", "H"];
        let xyz = [
            [0.000, 0.866, 0.000],
            [-0.750, -0.433, 0.000],
            [0.750, -0.433, 0.000],
            [0.000, 1.460, 0.910],
            [0.000, 1.460, -0.910],
            [-1.265, -0.730, 0.910],
            [-1.265, -0.730, -0.910],
            [1.265, -0.730, 0.910],
            [1.265, -0.730, -0.910],
        ];
        let m = MolecularSystem::new(
            symbols
                .iter()
                .map(|s| Element::parse_token(s).unwrap())
                .collect(),
            &positions::<Angstrom>(&xyz),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        assert!(cut(&m, [0, 1]).unwrap().is_none());
        assert!(cut(&m, [0, 3]).unwrap().is_some());
    }

    fn molecule(
        symbols: &[&str],
        xyz: &[[f64; 3]],
        charge: i32,
        multiplicity: u32,
    ) -> MolecularSystem {
        MolecularSystem::new(
            symbols
                .iter()
                .map(|s| Element::parse_token(s).unwrap())
                .collect(),
            &positions::<Angstrom>(xyz),
            SpinCharge {
                charge,
                multiplicity,
            },
            None,
        )
        .unwrap()
    }

    #[test]
    fn a_cleavage_is_the_charges_of_the_fragments() {
        let charges = |q, h| {
            Cleavage::of(q, h)
                .into_iter()
                .map(|c| c.charges)
                .collect::<Vec<_>>()
        };
        assert_eq!(charges(0, false), vec![[0, 0]]);
        assert_eq!(charges(0, true), vec![[0, 0], [1, -1], [-1, 1]]);
        // A charged molecule: its charge on either fragment.
        assert_eq!(charges(1, false), vec![[1, 0], [0, 1]]);
        assert_eq!(charges(1, true), vec![[1, 0], [0, 1], [2, -1], [-1, 2]]);
        assert_eq!(charges(-1, false), vec![[-1, 0], [0, -1]]);
        let names: Vec<String> = Cleavage::of(0, true)
            .into_iter()
            .map(Cleavage::name)
            .collect();
        assert_eq!(
            names,
            ["homolytic", "heterolytic (+/-)", "heterolytic (-/+)"]
        );
        assert_eq!(Cleavage { charges: [1, 0] }.name(), "charges +1/0");
        assert_eq!(Cleavage { charges: [-1, 2] }.name(), "charges -1/+2");
        assert_eq!(FragmentSpin::parse("Ground").unwrap(), FragmentSpin::Ground);
        assert_eq!(FragmentSpin::parse("lowest").unwrap(), FragmentSpin::Lowest);
        assert!(FragmentSpin::parse("high").is_err());
    }

    /// CH4+ with a hydrogen atom first: both fragments take the charge in turn, whatever the
    /// order of the atoms (the four C-H bonds, H first or C first, are the same three lines),
    /// and the cleavage that would leave H with charge +2 is left out (it once took the
    /// molecule itself for that fragment).
    #[test]
    fn a_charged_molecule_is_cut_with_its_charge_on_either_fragment() {
        let m = molecule(
            &["H", "C", "H", "H", "H"],
            &[
                [0.629, 0.629, 0.629],
                [0.0, 0.0, 0.0],
                [-0.629, -0.629, 0.629],
                [-0.629, 0.629, -0.629],
                [0.629, -0.629, -0.629],
            ],
            1,
            2,
        );
        let bonds = bonds_of(&m, &None).unwrap();
        assert_eq!(bonds, vec![[0, 1], [1, 2], [1, 3], [1, 4]]);
        let plan = plan(&m, 1, 2, &bonds, &Cleavage::of(1, true)).unwrap();
        assert!(plan.lines.iter().all(|l| l.bonds.len() == 4));
        let found: Vec<(String, [i32; 2], [u32; 2])> = plan
            .lines
            .iter()
            .map(|l| {
                let [a, b] = l.fragments.map(|k| &plan.species[k]);
                (
                    l.cleavage.name(),
                    [a.charge, b.charge],
                    [a.multiplicity, b.multiplicity],
                )
            })
            .collect();
        assert_eq!(
            found,
            vec![
                ("charges +1/0".to_string(), [1, 0], [1, 2]),
                ("charges 0/+1".to_string(), [0, 1], [2, 1]),
                ("charges -1/+2".to_string(), [-1, 2], [1, 2]),
            ]
        );
        assert!(plan.lines.iter().all(|l| !l.fragments.contains(&0)));
        assert_eq!(
            plan.notes,
            vec![
                "H with charge +2 would have fewer than no electrons: that cleavage of H1-C2 \
                 C2-H3 C2-H4 C2-H5 is left out"
                    .to_string()
            ]
        );
    }

    /// Ethane: the six C-H bonds are one line for each cleavage, and the two heterolytic
    /// cleavages of the C-C bond (CH3+ and CH3-, either way round) are one line.
    #[test]
    fn the_same_pair_of_species_is_one_line() {
        let m = molecule(
            &["C", "C", "H", "H", "H", "H", "H", "H"],
            &[
                [0.000, 0.000, 0.765],
                [0.000, 0.000, -0.765],
                [1.018, 0.000, 1.164],
                [-0.509, 0.882, 1.164],
                [-0.509, -0.882, 1.164],
                [-1.018, 0.000, -1.164],
                [0.509, -0.882, -1.164],
                [0.509, 0.882, -1.164],
            ],
            0,
            1,
        );
        let bonds = bonds_of(&m, &None).unwrap();
        let plan = plan(&m, 0, 1, &bonds, &Cleavage::of(0, true)).unwrap();
        let found: Vec<(String, usize)> = plan
            .lines
            .iter()
            .map(|l| (bond_text(&m, &l.bonds), l.bonds.len()))
            .collect();
        assert_eq!(found.len(), 5, "{found:?}");
        assert_eq!(
            found.iter().filter(|(_, n)| *n == 1).count(),
            2,
            "{found:?}"
        );
        assert_eq!(
            found.iter().filter(|(_, n)| *n == 6).count(),
            3,
            "{found:?}"
        );
        // AB, CH3 (radical, cation, anion), C2H5 (three), H (three).
        assert_eq!(plan.species.len(), 10);
        assert!(plan.notes.is_empty());
        assert_eq!(
            bond_list(&m, &plan.lines[2].bonds[1..]),
            "C1-H4 C1-H5 C2-H6 C2-H7 C2-H8"
        );
    }

    /// Constraints, bias potentials and ONIOM layers name atoms of the molecule, which the
    /// fragments number otherwise: refused with the names of the options.
    #[test]
    fn options_that_name_atoms_are_refused() {
        for extra in [&["--fix_atoms", "1"][..], &["-ma", "150", "1", "2"]] {
            let mut args = vec!["molecule.xyz".to_string()];
            args.extend(extra.iter().map(|s| s.to_string()));
            let p = crate::cli::option::parser("run_bde", RUN_BDE)
                .parse(args)
                .unwrap();
            let e = BdeConfig::from_args(&p).unwrap_err().to_string();
            assert!(e.contains("name atoms of the molecule"), "{extra:?}: {e}");
        }
    }

    #[test]
    fn a_molecule_of_two_parts_is_refused() {
        let m = molecule(
            &["H", "H", "H", "H"],
            &[
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.74],
                [3.0, 0.0, 0.0],
                [3.0, 0.0, 0.74],
            ],
            0,
            1,
        );
        assert!(plan(&m, 0, 1, &[[0, 1]], &Cleavage::of(0, false)).is_err());
    }
}
