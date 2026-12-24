//! `edamain`: the energy decomposition of a structure or of every structure of a trajectory into
//! the distortion of its fragments and the interaction between them, and, with a calculator that
//! divides its energy (the built-in g-xTB), the parts of the interaction
//! ([`crate::workflow::fragment_analysis`], [`crate::pes::fragments`];
//! `docs/source/energy_decomposition.md`). `-eda` of `optmain` and `ircmain` runs the same for the
//! optimized structure and for the path of the IRC, in `eda/` of the run directory.
//!
//! Files in the run directory: `eda.csv` (one line per structure, kcal/mol), `eda_terms.csv`
//! (every term of every state of the decomposition, Hartree), `fragment_N.xyz` (what the
//! distortion is counted from), and for a trajectory the figures `eda.svg`/`.png` (energy,
//! distortion, interaction) and `eda_parts.svg`/`.png` (the parts of the interaction).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use super::calculator::{calculator_name, calculator_options};
use super::charge_spin::{state_spec, StateSpec};
use super::mapper_settings::SHARED_KEYS;
use super::option::reject_unavailable;
use super::settings::{settings_json, RUN_SETTINGS_FILE};
use super::spec::EDAMAIN;
use crate::core_infra::arg_parser::{parse_atom_list, ParsedArgs};
use crate::core_infra::clock::DateTime;
use crate::core_infra::log::{Level, Logger};
use crate::core_infra::viz::color::Rgb;
use crate::core_infra::viz::figure::{PlotFigure, PlotSeries, PlotStyle};
use crate::domain::{AtomId, MolecularSystem, Quantity, SpinCharge, Units};
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::io::xyz::{format_xyz_system, read_xyz_trajectory_file};
use crate::opt::convergence::ConvergenceCriteria;
use crate::opt::state_machine::OptimizerSettings;
use crate::pes::calculator::Calculator;
use crate::pes::fragments::{fragments_of, Fragment};
use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};
use crate::workflow::explore::identity::DEFAULT_BOND_SCALE;
use crate::workflow::fragment_analysis::{
    analyze, AnalysisSettings, FragmentAnalysis, StrainReference,
};
use crate::workflow::journal::RunJournal;
use crate::workflow::mapper::channels::molecules;
use crate::workflow::observers::{ProgressLog, StopFile};
use crate::workflow::Observer;

/// Settings of a calculator that name atoms of the whole structure: its fragments have others.
const NAMING_ATOMS: [&str; 4] = [
    "caps",
    "eeqbc_fragments",
    "eeqbc_fragment_charges",
    "spin_texture",
];

/// The settings of a run.
#[derive(Debug, Clone)]
pub struct EdamainConfig {
    /// The structures or trajectories.
    pub inputs: Vec<PathBuf>,
    /// The settings in effect as a settings document (`settings.json`).
    pub settings_document: String,
    /// The run directory to continue or to write to; `None`: a new one.
    pub restart_dir: Option<PathBuf>,
    /// The calculator and its settings.
    pub calculator: String,
    /// Its settings.
    pub calculator_options: CalculatorOptions,
    /// Charge and multiplicity of the structure.
    pub state: StateSpec,
    /// The atoms of the fragments (0-based); `None`: the molecules of the structure.
    pub fragments: Option<Vec<Vec<usize>>>,
    /// The charges of the fragments.
    pub charges: Option<Vec<i32>>,
    /// Their multiplicities (negative: beta spin).
    pub multiplicities: Option<Vec<i64>>,
    /// The reference of the distortion.
    pub reference: StrainReference,
    /// Distances listed with every structure.
    pub distances: Vec<[AtomId; 2]>,
    /// Every so many structures of a trajectory are taken (the first, the last and the highest
    /// always).
    pub every: usize,
    /// Whether the arc length is counted from the structure of the highest energy (the
    /// transition state of an IRC) and not from the first.
    pub from_highest: bool,
    /// The convergence criteria of the optimizations of the fragments.
    pub criteria: ConvergenceCriteria,
    /// Their largest number of iterations.
    pub max_iterations: usize,
}

fn integers<T: std::str::FromStr>(p: &ParsedArgs, key: &str) -> MoptResult<Option<Vec<T>>> {
    let list = p.get_list(key);
    if list.is_empty() {
        return Ok(None);
    }
    list.iter()
        .map(|t| {
            t.parse::<T>()
                .map_err(|_| MoptError::parse(format!("-{key}: '{t}' is no integer")))
        })
        .collect::<MoptResult<Vec<T>>>()
        .map(Some)
}

impl EdamainConfig {
    /// The settings of the command line of `edamain`.
    pub fn from_args(p: &ParsedArgs) -> MoptResult<Self> {
        reject_unavailable(p, EDAMAIN)?;
        // What bends the surface or names atoms has no meaning for the fragments.
        let own: Vec<&str> = SHARED_KEYS
            .iter()
            .copied()
            .filter(|k| !matches!(*k, "update_projection" | "constraint_method"))
            .filter(|k| p.is_present(k))
            .collect();
        if !own.is_empty() {
            return Err(MoptError::unsupported(format!(
                "edamain analyses the energy of the calculator: {} (constraints and bias \
                 potentials) are not taken",
                own.join(", ")
            )));
        }
        let mut config = Self::of_run(p)?;
        config.settings_document = settings_json(p, EDAMAIN).to_string_pretty();
        for name in &p.positionals {
            let found = crate::core_infra::glob::expand(name)?;
            if found.is_empty() {
                return Err(MoptError::config(format!("no file matches '{name}'")));
            }
            config.inputs.extend(found);
        }
        if config.inputs.is_empty() {
            return Err(MoptError::config(
                "edamain needs a structure or a trajectory (xyz)",
            ));
        }
        Ok(config)
    }

    /// The settings of `-eda` of another command; its structures are set by it.
    pub fn of_run(p: &ParsedArgs) -> MoptResult<Self> {
        let calculator_options = calculator_options(p)?;
        for (given, what) in [
            (calculator_options.oniom.is_some(), "ONIOM (-oniom)"),
            (
                p.get_usize("excited_state", 0)? > 0,
                "an excited state (-es)",
            ),
            (
                !p.get_list("model_function").is_empty(),
                "a function of several states (-mf)",
            ),
            (p.get_bool("variable_cell", false), "a variable cell (-vc)"),
        ] {
            if given {
                return Err(MoptError::unsupported(format!(
                    "the energy decomposition (-eda) with {what}"
                )));
            }
        }
        for (key, _) in &calculator_options.extra {
            if NAMING_ATOMS.contains(&key.as_str()) {
                return Err(MoptError::unsupported(format!(
                    "the energy decomposition with -calc_opt {key}, which names atoms of the \
                     whole structure (the fragments have other numbers)"
                )));
            }
        }
        let fragments = match p.get_list("eda") {
            [] => None,
            [one] if one.eq_ignore_ascii_case("auto") => None,
            list => Some(
                list.iter()
                    .map(|t| parse_atom_list("-eda", t, None))
                    .collect::<MoptResult<Vec<_>>>()?,
            ),
        };
        let distances = p
            .get_list("eda_dist")
            .iter()
            .map(
                |t| match parse_atom_list("-eda_dist", t, None)?.as_slice() {
                    [a, b] => Ok([AtomId::new(*a), AtomId::new(*b)]),
                    _ => Err(MoptError::parse(format!(
                        "-eda_dist: '{t}' is no pair of atoms (as 1,4)"
                    ))),
                },
            )
            .collect::<MoptResult<Vec<_>>>()?;
        let every = p.get_usize("eda_every", 1)?;
        if every == 0 {
            return Err(MoptError::parse("-eda_every: a positive number"));
        }
        Ok(Self {
            inputs: Vec::new(),
            settings_document: String::new(),
            restart_dir: None,
            calculator: calculator_name(p)?,
            calculator_options,
            state: state_spec(p)?,
            fragments,
            charges: integers(p, "eda_charges")?,
            multiplicities: integers(p, "eda_mults")?,
            reference: StrainReference::parse(p.get_str("eda_reference", "relaxed"))?,
            distances,
            every,
            from_highest: false,
            criteria: ConvergenceCriteria::from_flags(
                p.get_bool("tight_convergence_criteria", false),
                p.get_bool("loose_convergence_criteria", false),
                false,
            ),
            max_iterations: 1000,
        })
    }

    /// The settings for the structure or trajectory `file` of a run in `dir`, whose structures
    /// have the state `state`.
    pub fn for_run(&self, file: &Path, state: SpinCharge, dir: PathBuf) -> Self {
        Self {
            inputs: vec![file.to_path_buf()],
            restart_dir: Some(dir),
            state: StateSpec {
                charge: Some(i64::from(state.charge)),
                multiplicity: Some(i64::from(state.multiplicity)),
            },
            ..self.clone()
        }
    }
}

/// The settings of the command line `args` (the options of `edamain`).
pub fn config_from_cli(args: &[&str]) -> MoptResult<EdamainConfig> {
    EdamainConfig::from_args(&super::option::parser("edamain", EDAMAIN).parse(args)?)
}

/// The result of one input.
#[derive(Debug, Clone)]
pub struct EdamainResult {
    /// The run directory.
    pub directory: PathBuf,
    /// The fragments.
    pub fragments: Vec<Fragment>,
    /// The numbers (from 1) of the structures in the file.
    pub numbers: Vec<usize>,
    /// The position of every structure along the path (amu^(1/2) Bohr).
    pub coordinate: Vec<f64>,
    /// The analysis.
    pub analysis: FragmentAnalysis,
}

/// Run `edamain` on its inputs.
pub fn run_with(
    config: &EdamainConfig,
    base: &Path,
    console: Option<Level>,
    registry: &CalculatorRegistry,
) -> MoptResult<Vec<EdamainResult>> {
    config
        .inputs
        .iter()
        .map(|input| run_one(config, input, base, console, registry).context(input.display()))
        .collect()
}

/// The numbers (from 0) of the structures taken: every `every`-th, the first, the last, and the
/// highest by the energies `energies` of the file.
fn taken(energies: &[Option<f64>], every: usize) -> Vec<usize> {
    let n = energies.len();
    let highest = (0..n)
        .filter(|&k| energies[k].is_some())
        .max_by(|&a, &b| energies[a].total_cmp_or_low(energies[b]));
    (0..n)
        .filter(|&k| k % every == 0 || k + 1 == n || Some(k) == highest)
        .collect()
}

trait TotalOrder {
    fn total_cmp_or_low(self, other: Self) -> std::cmp::Ordering;
}

impl TotalOrder for Option<f64> {
    fn total_cmp_or_low(self, other: Self) -> std::cmp::Ordering {
        self.unwrap_or(f64::NEG_INFINITY)
            .total_cmp(&other.unwrap_or(f64::NEG_INFINITY))
    }
}

/// The molecules of the structures as the fragments: those of the first structure, or of the
/// last where the first is one molecule.
fn molecules_of(structures: &[MolecularSystem]) -> MoptResult<Vec<Vec<usize>>> {
    for sys in structures.first().into_iter().chain(structures.last()) {
        let found = molecules(sys, DEFAULT_BOND_SCALE);
        if found.len() > 1 {
            return Ok(found);
        }
    }
    Err(MoptError::config(
        "the first and the last structure are one molecule each: give the fragments by their \
         atoms (-eda 1-6 7-16)",
    ))
}

fn atom_ranges(atoms: &[usize]) -> String {
    let mut sorted = atoms.to_vec();
    sorted.sort_unstable();
    let mut out = String::new();
    let mut k = 0;
    while k < sorted.len() {
        let mut end = k;
        while end + 1 < sorted.len() && sorted[end + 1] == sorted[end] + 1 {
            end += 1;
        }
        if !out.is_empty() {
            out.push(',');
        }
        let _ = write!(out, "{}", sorted[k] + 1);
        if end > k {
            let _ = write!(out, "-{}", sorted[end] + 1);
        }
        k = end + 1;
    }
    out
}

fn kcal(h: f64) -> f64 {
    h * Units::HARTREE_TO_KCAL_MOL
}

fn run_one(
    config: &EdamainConfig,
    input: &Path,
    base: &Path,
    console: Option<Level>,
    registry: &CalculatorRegistry,
) -> MoptResult<EdamainResult> {
    let spin = config.state.of_file(input)?;
    let frames = read_xyz_trajectory_file(input, spin, None)?.frames;
    let energies: Vec<Option<f64>> = frames.iter().map(|f| f.energy.map(|e| e.value())).collect();
    let numbers = taken(&energies, config.every);
    let structures: Vec<MolecularSystem> = numbers
        .iter()
        .map(|&k| {
            let mut s = frames[k].system.clone();
            s.spin_charge = spin;
            s
        })
        .collect();
    let first = structures
        .first()
        .ok_or_else(|| MoptError::config("the file has no structure"))?;
    let atoms = match &config.fragments {
        Some(list) => list.clone(),
        None => molecules_of(&structures)?,
    };
    let fragments = fragments_of(
        first,
        &atoms,
        config.charges.as_deref(),
        config.multiplicities.as_deref(),
    )?;
    let evaluations_before = registry.counts();
    let create = |sys: &MolecularSystem| {
        registry.create(&config.calculator, &config.calculator_options, sys)
    };
    let whole = create(first)?;
    if whole.uses_electrons() {
        first.spin_charge.check_electrons(&first.elements)?;
    }
    let mut parts = Vec::with_capacity(fragments.len());
    for (k, f) in fragments.iter().enumerate() {
        let sys = f.of(first)?;
        if whole.uses_electrons() {
            sys.spin_charge
                .check_electrons(&sys.elements)
                .context(format!("fragment {}", k + 1))?;
        }
        parts.push(create(&sys).context(format!("fragment {}", k + 1))?);
    }

    let dir = match &config.restart_dir {
        Some(d) => d.clone(),
        None => {
            let now = DateTime::now_utc();
            PathBuf::from(format!(
                "{}_EDA_{}",
                crate::core_infra::paths::run_stem(base, &now.date_dir(), input).to_string_lossy(),
                now.timestamp()
            ))
        }
    };
    std::fs::create_dir_all(&dir)?;
    let log = console.map_or_else(Logger::silent, Logger::console);
    log.add_file(dir.join("mopt.log"), Level::Debug)?;
    log.info(&format!(
        "mopt-rs {} edamain: {}",
        crate::VERSION,
        input.display()
    ));
    if !config.settings_document.is_empty() {
        std::fs::write(
            dir.join(RUN_SETTINGS_FILE),
            format!("{}\n", config.settings_document),
        )?;
    }
    log.info(&format!("Calculator: {}", whole.description()));
    for paper in whole.citations().iter().chain(&citations()) {
        log.info(&format!("Reference: {paper}"));
    }
    for (k, f) in fragments.iter().enumerate() {
        log.info(&format!(
            "Fragment {}: atoms {}; charge {}, multiplicity {}{}",
            k + 1,
            atom_ranges(&f.atoms),
            f.spin_charge.charge,
            f.spin_charge.multiplicity,
            if f.beta { " (beta spin)" } else { "" }
        ));
    }
    if structures.len() > 1 {
        log.info(&format!(
            "Structures: {} of the {} of the file",
            structures.len(),
            frames.len()
        ));
    }
    let journal = RunJournal::open_with(&dir, registry.replay())?;
    let whole_journaled = journal.wrap("main", whole.as_ref());
    let parts_journaled: Vec<_> = parts
        .iter()
        .enumerate()
        .map(|(k, c)| journal.wrap(&format!("fragment_{}", k + 1), c.as_ref()))
        .collect();
    let part_calcs: Vec<&dyn Calculator> = parts_journaled
        .iter()
        .map(|c| c as &dyn Calculator)
        .collect();
    let settings = AnalysisSettings {
        fragments: fragments.clone(),
        reference: config.reference,
        distances: config.distances.clone(),
        optimizer: OptimizerSettings {
            criteria: config.criteria,
            max_iterations: config.max_iterations,
            rigid_body_invariant: whole.is_rigid_body_invariant(),
            model_hessian: Some("lindh".to_string()),
            ..OptimizerSettings::default()
        },
    };
    let mut progress_log = ProgressLog::new(log.clone(), config.criteria);
    let mut stop = StopFile::new(&dir, log.clone());
    let mut observers: [&mut dyn Observer; 2] = [&mut progress_log, &mut stop];
    let analysis = analyze(
        &structures,
        &settings,
        &whole_journaled,
        &part_calcs,
        &mut observers,
        &mut |k, s| {
            log.debug(&format!(
                "Structure {}: E = {:.10} Hartree, interaction {:.3} kcal/mol",
                numbers[k] + 1,
                s.energy,
                kcal(s.interaction())
            ));
        },
    )?;
    let origin = if config.from_highest {
        analysis
            .structures
            .iter()
            .max_by(|a, b| a.energy.total_cmp(&b.energy))
            .map_or(0.0, |s| s.arc_length)
    } else {
        0.0
    };
    let result = EdamainResult {
        directory: dir,
        fragments,
        numbers: numbers.iter().map(|k| k + 1).collect(),
        coordinate: analysis
            .structures
            .iter()
            .map(|s| s.arc_length - origin)
            .collect(),
        analysis,
    };
    write_outputs(&result, config, &log)?;
    log.info(
        &registry
            .counts()
            .since(&evaluations_before)
            .line("this input"),
    );
    log.info(&format!(
        "Energy decomposition: {}",
        result.directory.join("eda.csv").display()
    ));
    log.flush();
    Ok(result)
}

fn citations() -> Vec<String> {
    [
        "distortion/interaction (activation strain) model: F. M. Bickelhaupt, K. N. Houk, Angew. \
         Chem. Int. Ed. 2017, 56, 10070, doi:10.1002/anie.201701486",
    ]
    .iter()
    .map(ToString::to_string)
    .collect()
}

/// The columns of `eda.csv` and their values (kcal/mol, Angstrom, e).
fn table(r: &EdamainResult, config: &EdamainConfig) -> (Vec<String>, Vec<Vec<f64>>) {
    let n = r.fragments.len();
    let strained = config.reference != StrainReference::None;
    let divided = r.analysis.structures.iter().all(|s| s.terms.is_some());
    let mut names = Vec::new();
    if strained {
        names.push("relative_energy_kcal_mol".to_string());
        names.push("strain_kcal_mol".to_string());
        names.extend((1..=n).map(|k| format!("strain_{k}_kcal_mol")));
    }
    names.push("interaction_kcal_mol".to_string());
    if divided {
        for part in [
            "electrostatic",
            "exchange_repulsion",
            "orbital",
            "dispersion",
        ] {
            names.push(format!("{part}_kcal_mol"));
        }
        names.extend((1..=n).map(|k| format!("charge_shift_{k}_e")));
    }
    for [a, b] in &config.distances {
        names.push(format!(
            "distance_{}_{}_angstrom",
            a.index() + 1,
            b.index() + 1
        ));
    }
    let rows = r
        .analysis
        .structures
        .iter()
        .map(|s| {
            let mut row = Vec::with_capacity(names.len());
            if strained {
                row.push(kcal(s.relative_energy().unwrap_or(f64::NAN)));
                row.push(kcal(s.total_strain().unwrap_or(f64::NAN)));
                row.extend(s.strain.iter().map(|&x| kcal(x)));
            }
            row.push(kcal(s.interaction()));
            if let (true, Some(t)) = (divided, &s.terms) {
                let p = &t.parts;
                row.extend(
                    [
                        p.electrostatic,
                        p.exchange_repulsion,
                        p.orbital,
                        p.dispersion,
                    ]
                    .map(kcal),
                );
                row.extend(&t.charge_shift);
            }
            row.extend(s.distances.iter().map(|d| d * Units::BOHR_TO_ANGSTROM));
            row
        })
        .collect();
    (names, rows)
}

fn write_outputs(r: &EdamainResult, config: &EdamainConfig, log: &Logger) -> MoptResult<()> {
    let dir = &r.directory;
    for (k, f) in r.analysis.references.iter().enumerate() {
        std::fs::write(
            dir.join(format!("fragment_{}.xyz", k + 1)),
            format_xyz_system(&f.system, Some(Quantity::new(f.energy))),
        )?;
        if !f.converged {
            log.warn(&format!(
                "The optimization of fragment {} did not converge; its distortion is counted \
                 from the structure it ended with",
                k + 1
            ));
        }
        if r.analysis
            .structures
            .iter()
            .any(|s| s.strain.get(k).is_some_and(|&x| kcal(x) < -0.05))
        {
            log.warn(&format!(
                "Fragment {} is lower in energy in the structure than its reference: it relaxed \
                 to another minimum or was started from a structure it is not relaxed in \
                 (-eda_reference first)",
                k + 1
            ));
        }
    }
    let (names, rows) = table(r, config);
    let mut csv = format!("structure,arc_length,energy_hartree,{}\n", names.join(","));
    for (k, row) in rows.iter().enumerate() {
        let _ = write!(
            csv,
            "{},{:.6},{:.12}",
            r.numbers[k], r.coordinate[k], r.analysis.structures[k].energy
        );
        for x in row {
            let _ = write!(csv, ",{x:.6}");
        }
        csv.push('\n');
    }
    std::fs::write(dir.join("eda.csv"), csv)?;

    let mut terms = String::new();
    for (k, s) in r.analysis.structures.iter().enumerate() {
        for state in s.terms.iter().flat_map(|t| &t.states) {
            if terms.is_empty() {
                terms.push_str("structure,state");
                for (name, _) in &state.terms {
                    let _ = write!(terms, ",{name}_hartree");
                }
                terms.push('\n');
            }
            let _ = write!(terms, "{},{}", r.numbers[k], state.state);
            for (_, x) in &state.terms {
                let _ = write!(terms, ",{x:.12}");
            }
            terms.push('\n');
        }
    }
    if !terms.is_empty() {
        std::fs::write(dir.join("eda_terms.csv"), terms)?;
    }

    // One structure in words, a path as a table of its extremes.
    let shown: Vec<usize> = if rows.len() == 1 {
        vec![0]
    } else {
        let highest = (0..rows.len()).max_by(|&a, &b| {
            r.analysis.structures[a]
                .energy
                .total_cmp(&r.analysis.structures[b].energy)
        });
        let mut s = vec![0, highest.unwrap_or(0), rows.len() - 1];
        s.dedup();
        s
    };
    for k in shown {
        log.info(&format!(
            "Structure {} (E = {:.10} Hartree{}):",
            r.numbers[k],
            r.analysis.structures[k].energy,
            if rows.len() > 1 {
                format!(", arc length {:.3} amu^(1/2) Bohr", r.coordinate[k])
            } else {
                String::new()
            }
        ));
        for (name, x) in names.iter().zip(&rows[k]) {
            let (label, unit) = ["_kcal_mol", "_angstrom", "_e"]
                .iter()
                .find_map(|u| Some((name.strip_suffix(u)?, *u)))
                .unwrap_or((name, ""));
            log.info(&format!(
                "  {:<28}{x:>12.4} {}",
                label.replace('_', " "),
                match unit {
                    "_kcal_mol" => "kcal/mol",
                    "_angstrom" => "Angstrom",
                    "_e" => "e",
                    _ => "",
                }
            ));
        }
    }
    if rows.len() > 1 {
        figures(r, &names, &rows)?;
    }
    Ok(())
}

/// The curves along the path.
fn figures(r: &EdamainResult, names: &[String], rows: &[Vec<f64>]) -> MoptResult<()> {
    let draw = |file: &str, title: &str, curves: &[(&str, &str, Rgb)]| -> MoptResult<()> {
        let mut figure = PlotFigure::new(title, "arc length (amu^0.5 Bohr)", "energy (kcal/mol)");
        for (column, label, color) in curves {
            let Some(c) = names.iter().position(|n| n == column) else {
                continue;
            };
            figure.add_series(PlotSeries {
                label: (*label).to_string(),
                xs: r.coordinate.clone(),
                ys: rows.iter().map(|row| row[c]).collect(),
                color: *color,
                style: PlotStyle::LinePoints,
            });
        }
        if figure.series.len() > 1 {
            figure.save(r.directory.join(format!("{file}.svg")))?;
            figure.save(r.directory.join(format!("{file}.png")))?;
        }
        Ok(())
    };
    draw(
        "eda",
        "Distortion and interaction",
        &[
            ("relative_energy_kcal_mol", "energy", Rgb::BLACK),
            ("strain_kcal_mol", "distortion", Rgb::BLUE),
            ("interaction_kcal_mol", "interaction", Rgb::RED),
        ],
    )?;
    draw(
        "eda_parts",
        "Parts of the interaction",
        &[
            ("interaction_kcal_mol", "interaction", Rgb::RED),
            ("electrostatic_kcal_mol", "electrostatic", Rgb::BLUE),
            (
                "exchange_repulsion_kcal_mol",
                "exchange-repulsion",
                Rgb::AMBER,
            ),
            ("orbital_kcal_mol", "orbital", Rgb::EMERALD),
            ("dispersion_kcal_mol", "dispersion", Rgb::MAGENTA),
        ],
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_first_the_last_and_the_highest_structure_are_always_taken() {
        let e = [0.0, 1.0, 2.0, 5.0, 3.0, 1.0, 0.0].map(Some);
        assert_eq!(taken(&e, 1), vec![0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(taken(&e, 4), vec![0, 3, 4, 6]);
        assert_eq!(taken(&[None; 6], 4), vec![0, 4, 5]);
    }

    #[test]
    fn atoms_are_named_in_ranges() {
        assert_eq!(atom_ranges(&[0, 1, 2, 5, 7, 8]), "1-3,6,8-9");
    }

    #[test]
    fn the_options_are_read_and_checked() {
        let c = config_from_cli(&[
            "path.xyz",
            "-os",
            "gxtb",
            "-eda",
            "1-6",
            "7-16",
            "-eda_charges",
            "0",
            "-1",
            "-eda_mults",
            "2",
            "-2",
            "-eda_dist",
            "1,7",
            "-eda_every",
            "3",
            "-eda_reference",
            "first",
        ]);
        // The file does not exist: the names are read as they are.
        let c = match c {
            Ok(c) => c,
            Err(e) => {
                assert!(e.to_string().contains("no file matches"), "{e}");
                return;
            }
        };
        assert_eq!(c.fragments.unwrap()[1].len(), 10);
        assert_eq!(c.charges, Some(vec![0, -1]));
        assert_eq!(c.multiplicities, Some(vec![2, -2]));
        assert_eq!(c.distances, vec![[AtomId::new(0), AtomId::new(6)]]);
        assert_eq!((c.every, c.reference), (3, StrainReference::First));
    }

    #[test]
    fn surfaces_without_a_decomposition_are_refused() {
        for (args, word) in [
            (vec!["-es", "1"], "excited state"),
            (vec!["-calc_opt", "spin_texture=1:x"], "names atoms"),
            (vec!["-eda_dist", "1,2,3"], "no pair"),
            (vec!["-eda_every", "0"], "positive"),
            (vec!["-eda_reference", "other"], "relaxed"),
            (vec!["-kp", "1.0", "1.5", "1,2"], "bias"),
        ] {
            let mut all = vec!["x.xyz", "-os", "gxtb"];
            all.extend(args);
            let e = config_from_cli(&all).unwrap_err().to_string();
            assert!(e.contains(word), "{all:?}: {e}");
        }
    }
}
