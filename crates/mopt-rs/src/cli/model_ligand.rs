//! `-mlig NAME ATOMS`: a model ligand by its name, for every command with a calculator.
//!
//! A model ligand is a kind of model atoms of the built-in g-xTB (`-calc_opt caps=...`) and a soft
//! body on every bond to them (`-softbody`). `-mlig` takes the parameters of both from a table: the one
//! that is built in (`PMe3`), or a table that `run_biasopt` wrote (`ligands/species_parameters.csv:PMe3`).
//! What it stands for is written into those two options where they are read, so that everything that
//! holds for them holds for it.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::path::Path;

use crate::core_infra::arg_parser::{parse_atom_list, ParsedArgs};
use crate::error::{MoptError, MoptResult};
use crate::pes::native::gxtb::caps::CapParameter;
use crate::workflow::bias_opt::species::SpeciesTable;

/// The destination of the option.
pub const KEY: &str = "model_ligand";
/// Its flag.
const FLAG: &str = "-mlig";
/// The table of a name without a file.
const TABLE: &str = "builtin:phosphines";

/// One model ligand of a structure (atoms from 1 on).
#[derive(Debug, Clone, PartialEq)]
struct Named {
    name: String,
    donor: usize,
    caps: Vec<usize>,
    /// The metal atoms that may have a vacant site.
    metals: Vec<usize>,
    /// Further atoms of the same ligand, such as the bridge of a chelating one: its bodies do not
    /// act on them.
    own: Vec<usize>,
    /// The columns of the model atoms, as `caps` takes them, and those of the soft bodies. Both may
    /// have a `repulsion`; the columns of the bodies begin with `attraction`.
    model_atoms: Vec<(String, f64)>,
    bodies: Vec<(String, f64)>,
}

impl Named {
    /// The value of a column of the soft bodies.
    fn value(&self, column: &str, missing: f64) -> f64 {
        self.bodies
            .iter()
            .find(|(name, _)| name == column)
            .map_or(missing, |(_, v)| *v)
    }
}

fn joined(atoms: &[usize]) -> String {
    let texts: Vec<String> = atoms.iter().map(ToString::to_string).collect();
    texts.join(",")
}

/// The name of a ligand, the columns of its model atoms, and those of its soft bodies.
type Row = (String, Vec<(String, f64)>, Vec<(String, f64)>);

/// The row `what` stands for: `NAME` of the built-in table or `TABLE:NAME`.
fn row(what: &str) -> MoptResult<Row> {
    let (table, name) = what.rsplit_once(':').unwrap_or((TABLE, what));
    let read = SpeciesTable::named(table, Path::new("."))
        .map_err(|e| MoptError::parse(format!("{FLAG} {what}: {e}")))?;
    let Some((name, values)) = read.species.iter().find(|(n, _)| n == name) else {
        let known: Vec<&str> = read.species.iter().map(|(n, _)| n.as_str()).collect();
        return Err(MoptError::parse(format!(
            "{FLAG}: no ligand '{name}' in {table} (there are: {})",
            known.join(", ")
        )));
    };
    let columns: Vec<(String, f64)> = read
        .parameters
        .iter()
        .cloned()
        .zip(values.iter().copied())
        .collect();
    let mut columns = columns;
    let bodies = columns
        .iter()
        .position(|(c, _)| c == "attraction")
        .map(|at| columns.split_off(at))
        .filter(|b| b.iter().any(|(c, _)| c == "repulsion"));
    let known = |c: &str| CapParameter::ALL.iter().any(|q| q.name() == c);
    match bodies {
        Some(bodies) if !columns.is_empty() && columns.iter().all(|(c, _)| known(c)) => {
            Ok((name.clone(), columns, bodies))
        }
        _ => Err(MoptError::parse(format!(
            "{FLAG}: {table} is no table of model ligands with soft bodies (the parameters of the \
             model atoms such as level and potential, then attraction, repulsion, ...)"
        ))),
    }
}

/// The ligands that `p` names: groups of a name, `donor,model atoms`, and optionally `metal=ATOMS`
/// and `own=ATOMS`.
fn named(p: &ParsedArgs) -> MoptResult<Vec<Named>> {
    let mut out: Vec<Named> = Vec::new();
    let mut tokens = p.get_list(KEY).iter().peekable();
    while let Some(what) = tokens.next() {
        let (name, model_atoms, bodies) = row(what.trim())?;
        let atoms = tokens.next().ok_or_else(|| {
            MoptError::parse(format!(
                "{FLAG} {what}: the atoms are missing (the donor, then its model atoms: 2,3-5)"
            ))
        })?;
        // The first is the donor; a list alone would be sorted.
        let (donor, caps) = atoms.split_once(',').ok_or_else(|| {
            MoptError::parse(format!(
                "{FLAG} {what}: '{atoms}' is not the donor and its model atoms (2,3-5)"
            ))
        })?;
        let one_based = |text: &str| -> MoptResult<Vec<usize>> {
            Ok(parse_atom_list(FLAG, text, None)?
                .into_iter()
                .map(|a| a + 1)
                .collect())
        };
        let donor = one_based(donor)?;
        let caps = one_based(caps)?;
        let &[donor] = donor.as_slice() else {
            return Err(MoptError::parse(format!(
                "{FLAG} {what}: '{atoms}' has no single donor atom in front"
            )));
        };
        if caps.contains(&donor) {
            return Err(MoptError::parse(format!(
                "{FLAG} {what}: atom {donor} is the donor and a model atom"
            )));
        }
        let (mut metals, mut own) = (Vec::new(), Vec::new());
        while let Some(token) = tokens.peek() {
            if let Some(text) = token.strip_prefix("metal=") {
                metals = one_based(text)?;
            } else if let Some(text) = token.strip_prefix("own=") {
                own = one_based(text)?;
            } else {
                break;
            }
            tokens.next();
        }
        if let Some(a) = own.iter().find(|a| **a == donor || metals.contains(a)) {
            return Err(MoptError::parse(format!(
                "{FLAG} {what}: atom {a} of own= is the donor or a metal atom (own= names the rest \
                 of the ligand, such as the bridge between two donors)"
            )));
        }
        out.push(Named {
            name,
            donor,
            caps,
            metals,
            own,
            model_atoms,
            bodies,
        });
    }
    Ok(out)
}

/// Leave `line` for the log of the run, once in a process (the options are read for every step).
fn say_once(line: &str) {
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let Ok(mut said) = SAID.lock() else {
        return;
    };
    if !said.iter().any(|s| s == line) {
        said.push(line.to_string());
        crate::core_infra::log::notice(crate::core_infra::log::Level::Info, line);
    }
}

/// `extra` (the options of the calculator `calculator`) with the model atoms that `p` names.
pub fn with_model_atoms(
    p: &ParsedArgs,
    calculator: &str,
    mut extra: Vec<(String, String)>,
) -> MoptResult<Vec<(String, String)>> {
    let ligands = named(p)?;
    if ligands.is_empty() {
        return Ok(extra);
    }
    if !calculator.eq_ignore_ascii_case("gxtb") {
        return Err(MoptError::parse(format!(
            "{FLAG}: the model ligands are parameters of the built-in g-xTB (-os gxtb), not of \
             '{calculator}'"
        )));
    }
    if !p.get_list("oniom_flag").is_empty() {
        return Err(MoptError::unsupported(format!(
            "{FLAG} with ONIOM layers (the atoms of a layer have other numbers)"
        )));
    }
    let kinds: Vec<String> = ligands
        .iter()
        .map(|l| {
            let values: Vec<String> = l
                .model_atoms
                .iter()
                .map(|(name, v)| format!("{name}={v}"))
                .collect();
            format!("{}@{}", joined(&l.caps), values.join(","))
        })
        .collect();
    let kinds = kinds.join(";");
    match extra.iter_mut().find(|(key, _)| key == "caps") {
        Some((_, given)) => *given = format!("{given};{kinds}"),
        None => extra.push(("caps".to_string(), kinds)),
    }
    let names: Vec<String> = ligands
        .iter()
        .map(|l| {
            format!(
                "{} (atom {}, model atoms {})",
                l.name,
                l.donor,
                joined(&l.caps)
            )
        })
        .collect();
    say_once(&format!(
        "Model ligands (experimental, see model_ligands; compare electronic energies, their free \
         energies are not those of the real ligands): {}",
        names.join("; ")
    ));
    Ok(extra)
}

/// The model atoms (0-based) of the surface of `config`, by `-mlig` or by `-calc_opt caps=...`.
pub fn model_atoms(config: &super::optmain::OptmainConfig) -> MoptResult<Vec<usize>> {
    let given = config
        .calculator_options
        .extra
        .iter()
        .find(|(key, _)| key == "caps");
    let Some((_, text)) = given else {
        return Ok(Vec::new());
    };
    let caps = crate::pes::native::gxtb::caps::Caps::parse(text)?;
    Ok(caps.atoms().iter().map(|(atom, _)| *atom).collect())
}

/// The values of `-softbody` of `p`, with the bodies of the ligands it names behind them.
pub fn soft_bodies(p: &ParsedArgs) -> MoptResult<Vec<String>> {
    let mut out = p.get_list("soft_body").to_vec();
    let ligands = named(p)?;
    for l in &ligands {
        // The whole ligand does not feel its bodies: the substituents of other kinds too.
        let mut own: Vec<usize> = ligands
            .iter()
            .filter(|m| m.donor == l.donor)
            .flat_map(|m| m.caps.iter().chain(&m.own).copied())
            .collect();
        own.sort_unstable();
        own.dedup();
        for &cap in &l.caps {
            let others: Vec<usize> = own.iter().copied().filter(|a| *a != cap).collect();
            let list = |atoms: &[usize]| {
                if atoms.is_empty() {
                    "0".to_string()
                } else {
                    joined(atoms)
                }
            };
            for (column, missing) in [
                ("attraction", 0.0),
                ("repulsion", 0.0),
                ("agostic", 0.0),
                ("crowding", 0.0),
                ("dist", 2.5),
                ("ratio", 1.0),
                ("flat", 1.0),
            ] {
                out.push(l.value(column, missing).to_string());
            }
            out.push(format!("{},{cap}", l.donor));
            out.push(list(&others));
            out.push(list(&l.metals));
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn args(tokens: &[&str]) -> ParsedArgs {
        let mut p = ParsedArgs::default();
        p.present.insert(KEY.to_string());
        p.values.insert(
            KEY.to_string(),
            tokens.iter().map(ToString::to_string).collect(),
        );
        p
    }

    #[test]
    fn a_name_stands_for_model_atoms_and_bodies() {
        let p = args(&["PMe3", "2,3-5", "metal=1", "PF3", "7,8,9,10"]);
        let extra = with_model_atoms(&p, "gxtb", Vec::new()).unwrap();
        let caps = &extra[0].1;
        assert_eq!(extra[0].0, "caps");
        assert!(
            caps.starts_with("3,4,5@level=") && caps.contains(";8,9,10@level="),
            "{caps}"
        );
        assert!(crate::pes::native::gxtb::caps::Caps::parse(caps).is_ok());
        let bodies = soft_bodies(&p).unwrap();
        assert_eq!(bodies.len(), 60);
        assert_eq!(bodies[7..10], ["2,3", "4,5", "1"]);
        assert_eq!(bodies[57..], ["7,10", "8,9", "0"]);
        assert!(super::super::bias::parse_bias_option("-softbody", &bodies).is_ok());
    }

    #[test]
    fn a_donor_with_two_kinds_of_substituents_is_one_ligand() {
        let p = args(&["PMe3", "1,2-3", "PPh3", "1,4"]);
        let bodies = soft_bodies(&p).unwrap();
        assert_eq!(bodies[7..9], ["1,2", "3,4"]);
        assert_eq!(bodies[27..29], ["1,4", "2,3"]);
    }

    /// Two donors on a bridge: the bodies of neither act on it, and those of one donor act on the
    /// model atoms of the other, as those of two ligands do.
    #[test]
    fn the_bridge_of_a_chelating_ligand_does_not_feel_its_bodies() {
        let p = args(&[
            "PPh3", "2,8-9", "own=4-7", "metal=1", "PMe3", "3,10,11", "own=4-7",
        ]);
        let bodies = soft_bodies(&p).unwrap();
        assert_eq!(bodies.len(), 40);
        assert_eq!(bodies[7..10], ["2,8", "4,5,6,7,9", "1"]);
        assert_eq!(bodies[17..20], ["2,9", "4,5,6,7,8", "1"]);
        assert_eq!(bodies[27..30], ["3,10", "4,5,6,7,11", "0"]);
        assert!(super::super::bias::parse_bias_option("-softbody", &bodies).is_ok());
    }

    /// Three donors and more: one group for each; a donor in the middle has one substituent, and
    /// a donor without a table (atom 12 here) stays as it is and belongs to the ligand.
    #[test]
    fn a_ligand_with_three_donors_has_three_groups() {
        let p = args(&[
            "PPh3", "2,20-21", "own=5-12", "PMe3", "3,22", "own=5-12", "PPh3", "4,23,24",
            "own=5-12",
        ]);
        let extra = with_model_atoms(&p, "gxtb", Vec::new()).unwrap();
        let caps = crate::pes::native::gxtb::caps::Caps::parse(&extra[0].1).unwrap();
        let atoms: Vec<usize> = caps.atoms().iter().map(|(a, _)| *a).collect();
        assert_eq!(atoms, [19, 20, 21, 22, 23]);
        let bodies = soft_bodies(&p).unwrap();
        assert_eq!(bodies.len(), 50);
        assert_eq!(bodies[27..29], ["3,22", "5,6,7,8,9,10,11,12"]);
        assert_eq!(bodies[47..49], ["4,24", "5,6,7,8,9,10,11,12,23"]);
        assert!(super::super::bias::parse_bias_option("-softbody", &bodies).is_ok());
    }

    /// Every command with a calculator and bias potentials takes the name, and reads what the two
    /// options it stands for would say.
    #[test]
    fn every_command_reads_the_name() {
        use super::super::{option::parser, optmain::OptmainConfig, spec};
        for (command, options) in [
            ("optmain", spec::OPTMAIN),
            ("nebmain", spec::NEBMAIN),
            ("ieipmain", spec::IEIPMAIN),
            ("mdmain", spec::MDMAIN),
            ("confsearch", spec::CONFSEARCH),
            ("relaxedscan", spec::RELAXEDSCAN),
            ("orientsearch", spec::ORIENTSEARCH),
            ("freqmain", spec::FREQMAIN),
            ("ircmain", spec::IRCMAIN),
            ("etmain", spec::ETMAIN),
            ("run_autots", spec::RUN_AUTOTS),
            ("run_mapper", spec::RUN_MAPPER),
        ] {
            let p = parser(command, options)
                .parse(["-mlig", "PMe3", "2,3-5"])
                .unwrap();
            assert_eq!(p.get_list(KEY), ["PMe3", "2,3-5"], "{command}");
        }
        let read = |tokens: &[&str]| {
            let p = parser("optmain", spec::OPTMAIN).parse(tokens).unwrap();
            let c = OptmainConfig::from_args(&p).unwrap();
            (c.calculator_options.extra, c.bias_options, c.biases.len())
        };
        let by_name = read(&["x.xyz", "-os", "gxtb", "-mlig", "PMe3", "2,3-5"]);
        let caps = format!("caps={}", by_name.0[0].1);
        let mut long = vec!["x.xyz", "-os", "gxtb", "-calc_opt", &caps, "-softbody"];
        long.extend(by_name.1[0].1.iter().map(String::as_str));
        assert_eq!(by_name, read(&long));
        assert_eq!(by_name.2, 1);
    }

    #[test]
    fn what_cannot_be_is_refused() {
        for wrong in [
            &["PXyz3", "1,2-4"][..],
            &["PMe3"],
            &["PMe3", "2"],
            &["PMe3", "2-3,4"],
            &["PMe3", "2,4-5", "own=2,6"],
            &["PMe3", "2,4-5", "metal=1", "own=1"],
            &["PMe3", "2,2-4"],
            &["nofile.csv:PMe3", "1,2-4"],
        ] {
            assert!(soft_bodies(&args(wrong)).is_err(), "{wrong:?}");
        }
        assert!(with_model_atoms(&args(&["PMe3", "1,2-4"]), "gfn2xtb", Vec::new()).is_err());
        assert!(soft_bodies(&ParsedArgs::default()).unwrap().is_empty());
    }
}
