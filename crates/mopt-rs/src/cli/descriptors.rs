//! `run_descriptors`: the electronic descriptors of given structures with any calculator that
//! hands out its orbitals ([`crate::workflow::descriptors`]), and `-descriptors` of `optmain`
//! and `freqmain`.
//!
//! For every input structure (xyz; its charge and multiplicity from `-elec`/`-spin` or its
//! second line) a run directory `<date>/<stem>_DESC_<timestamp>/` gets `descriptors_global.csv`,
//! `descriptors_atoms.csv`, `descriptors_bonds.csv` (`descriptors_missing.txt` with what the
//! calculator could not give) and `mopt.log`. The command takes the options of `optmain` that
//! describe the calculator (`-os`, `-func`, `-bs`, `-calc_opt`, `-elec`, `-spin`, `-u`); the
//! others are ignored.
//!
//! `-desc` adds the descriptors of the crate `mopt-descriptors` (names, classes, or `geometry`,
//! `sterics`, `electronic`, `all`; `-desc list` prints the registry): the geometric and steric
//! ones on the inputs of the bond graph (`-desc_rings` gives the rings, `-desc_on` a descriptor
//! on given atoms, `-desc_sterimol` the bonds of Sterimol, `-desc_param` their parameters), and
//! further electronic ones from the orbitals (`-flu_ref` the references of FLU), the
//! descriptors of the molecule as a whole (classes `constitutional`, `topological`,
//! `autocorrelation`, `bcut`, `shape`, `morse`, `rdf` from the structure;
//! `electronic-autocorrelation`, `electronic-bcut`, `electronic-morse`, `cpsa`,
//! `charge-statistics`, `reactivity` from the calculation), with their
//! coordinate gradients by `-desc_gradients`
//! ([`crate::workflow::descriptors_extended`]: `descriptors_extended.csv`, `.json`,
//! `descriptors_gradients.csv`). Without `-desc` the files are those of 2.4.0 before it.
//!
//! **From files.** An input that is a Molden or fchk file (`.molden`, `.molf`, `.fchk`, `.fch`)
//! gives the structure and the orbitals of `N` itself, written by any program; `-wfn_minus` and
//! `-wfn_plus` name the files of `N - 1` and `N + 1` (one input then). No calculator is run
//! ([`crate::workflow::descriptors::descriptors_from_files`]); `-elec` and `-spin` give the
//! state where the file does not (fchk: `Charge`, `Multiplicity`; Molden: charge 0 and the
//! multiplicity of the occupations).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.4.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::path::{Path, PathBuf};

use super::calculator::{calculator_name, calculator_options};
use super::charge_spin::{state_spec, StateSpec};
use super::settings::settings_json;
use super::spec::RUN_DESCRIPTORS;
use crate::core_infra::arg_parser::ParsedArgs;
use crate::core_infra::clock::DateTime;
use crate::core_infra::log::{Level, Logger};
use crate::domain::MolecularSystem;
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::io::wavefunction_files::{first_wavefunction, is_wavefunction_path, structure_of};
use crate::io::xyz::read_xyz_file;
use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};
use crate::workflow::descriptors::{
    descriptors, descriptors_from_files, write_descriptors, Descriptors,
};
use crate::workflow::descriptors_extended::{
    extended, extended_from_files, write_extended, Extended, ExtendedOptions,
};

/// Settings of `run_descriptors`.
#[derive(Debug, Clone)]
pub struct DescriptorsConfig {
    /// Input structures (xyz).
    pub inputs: Vec<PathBuf>,
    /// The settings as given, for `settings.json`.
    pub settings_document: String,
    /// The calculator.
    pub calculator: String,
    /// Its options.
    pub calculator_options: CalculatorOptions,
    /// Charge and multiplicity.
    pub state: StateSpec,
    /// The descriptors of `-desc` and its companions.
    pub extended: ExtendedOptions,
    /// `-wfn_minus`: the Molden or fchk file of `N - 1` (with a file as the input).
    pub wfn_minus: Option<PathBuf>,
    /// `-wfn_plus`: the Molden or fchk file of `N + 1`.
    pub wfn_plus: Option<PathBuf>,
}

impl DescriptorsConfig {
    /// Settings from parsed arguments.
    pub fn from_args(p: &ParsedArgs) -> MoptResult<Self> {
        let inputs: Vec<PathBuf> = p.positionals.iter().map(PathBuf::from).collect();
        let extended = ExtendedOptions::parse(
            p.get_list("desc"),
            p.get_str("desc_rings", "auto"),
            p.get_list("desc_on"),
            p.get_list("desc_sterimol"),
            p.get_list("desc_param"),
            p.get_bool("desc_gradients", false),
            p.get_list("flu_ref"),
        )?;
        if inputs.is_empty() && !extended.list {
            return Err(MoptError::config(
                "run_descriptors needs an input structure (xyz, or a Molden or fchk file)",
            ));
        }
        let wfn_minus = p.get_opt_str("wfn_minus").map(PathBuf::from);
        let wfn_plus = p.get_opt_str("wfn_plus").map(PathBuf::from);
        if (wfn_minus.is_some() || wfn_plus.is_some())
            && (inputs.len() != 1 || !is_wavefunction_path(&inputs[0]))
        {
            return Err(MoptError::config(
                "-wfn_minus and -wfn_plus go with one input that is a Molden or fchk file (the \
                 orbitals of N)",
            ));
        }
        Ok(Self {
            inputs,
            settings_document: settings_json(p, RUN_DESCRIPTORS).to_string_pretty(),
            calculator: calculator_name(p)?,
            calculator_options: calculator_options(p)?,
            state: state_spec(p)?,
            extended,
            wfn_minus,
            wfn_plus,
        })
    }
}

/// Settings from a command line (without the command name).
pub fn config_from_cli(args: &[&str]) -> MoptResult<DescriptorsConfig> {
    let p = super::option::parser("run_descriptors", RUN_DESCRIPTORS).parse(args)?;
    DescriptorsConfig::from_args(&p)
}

/// The descriptors of one input.
#[derive(Debug, Clone)]
pub struct DescriptorsResult {
    /// Run directory.
    pub directory: PathBuf,
    /// The descriptors.
    pub descriptors: Descriptors,
    /// The descriptors of `-desc` (`None` without it).
    pub extended: Option<Extended>,
}

/// The descriptors of `sys` with the calculator `name` of `registry` written into `dir` and
/// `log` (`-descriptors` of `optmain` and `freqmain`).
pub fn write_for(
    registry: &CalculatorRegistry,
    name: &str,
    options: &CalculatorOptions,
    sys: &MolecularSystem,
    dir: &Path,
    log: &Logger,
) -> MoptResult<Descriptors> {
    let d = descriptors(registry, name, options, sys).context("the electronic descriptors")?;
    write_descriptors(&d, dir, log)?;
    Ok(d)
}

/// Run `run_descriptors` for every input with the calculators of `registry`, writing run
/// directories under `base`.
pub fn run_with(
    config: &DescriptorsConfig,
    base: &Path,
    console: Option<Level>,
    registry: &CalculatorRegistry,
) -> MoptResult<Vec<DescriptorsResult>> {
    if config.extended.list {
        let log = console.map_or_else(Logger::silent, Logger::console);
        log.info("The descriptors of mopt-descriptors (docs: descriptor_catalogue.md)");
        for line in mopt_descriptors::registry::table_markdown().lines() {
            log.info(line);
        }
        log.flush();
    }
    config
        .inputs
        .iter()
        .map(|input| {
            crate::core_infra::interrupt::check()?;
            let from_file = is_wavefunction_path(input);
            let sys = if from_file {
                let text = std::fs::read_to_string(input)
                    .map_err(|e| MoptError::Io(format!("{}: {e}", input.display())))?;
                let wf = first_wavefunction(&text, &input.display().to_string())?;
                structure_of(&wf, config.state.charge, config.state.multiplicity)?
            } else {
                let spin = config.state.of_file(input).context(input.display())?;
                read_xyz_file(input, spin, None).context(input.display())?
            };
            let now = DateTime::now_utc();
            let dir = PathBuf::from(format!(
                "{}_DESC_{}",
                crate::core_infra::paths::run_stem(base, &now.date_dir(), input).to_string_lossy(),
                now.timestamp()
            ));
            std::fs::create_dir_all(&dir)?;
            let log = console.map_or_else(Logger::silent, Logger::console);
            log.add_file(dir.join("mopt.log"), Level::Debug)?;
            log.info(&format!(
                "mopt-rs {} run_descriptors: {}",
                crate::VERSION,
                input.display()
            ));
            std::fs::write(
                dir.join("settings.json"),
                format!("{}\n", config.settings_document),
            )?;
            let descriptors = if from_file {
                log.info(&format!(
                    "The orbitals of N from {} (N - 1: {}, N + 1: {}); no calculator is run.",
                    input.display(),
                    config
                        .wfn_minus
                        .as_ref()
                        .map_or("none".to_string(), |p| p.display().to_string()),
                    config
                        .wfn_plus
                        .as_ref()
                        .map_or("none".to_string(), |p| p.display().to_string())
                ));
                let d = descriptors_from_files(
                    &sys,
                    input,
                    config.wfn_minus.as_deref(),
                    config.wfn_plus.as_deref(),
                )
                .context("the electronic descriptors from files")?;
                write_descriptors(&d, &dir, &log)?;
                d
            } else {
                write_for(
                    registry,
                    &config.calculator,
                    &config.calculator_options,
                    &sys,
                    &dir,
                    &log,
                )?
            };
            for line in config.extended.where_written() {
                log.info(&line);
            }
            let extended = if config.extended.any() {
                let e = if from_file {
                    extended_from_files(&sys, &descriptors, &config.extended)
                } else {
                    extended(
                        registry,
                        &config.calculator,
                        &config.calculator_options,
                        &sys,
                        &descriptors,
                        &config.extended,
                    )
                }
                .context("the descriptors of -desc")?;
                write_extended(&e, &dir, &log)?;
                Some(e)
            } else {
                None
            };
            log.flush();
            Ok(DescriptorsResult {
                directory: dir,
                descriptors,
                extended,
            })
        })
        .collect::<MoptResult<Vec<_>>>()
        .map_err(|e| e.context("run_descriptors"))
}
