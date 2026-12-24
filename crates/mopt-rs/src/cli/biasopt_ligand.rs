//! The section `model_ligand` of `run_biasopt` (experimental): the stage `learn` for real ligands,
//! whose substituents become model atoms of g-xTB ([`crate::workflow::model_ligand`]). For every
//! ligand its complexes with the probes are optimized, and the parameters of the model atoms are
//! fitted to the lone pair and to the interaction energies. The dispersion between the
//! substituents and the metal is taken from the interaction energies first: it grows with the
//! size of the substituents, belongs to their bulk, and would otherwise be fitted as electron
//! donation. The bulk is then either soft bodies, or ovoid potentials fitted to the
//! interaction with an inert atom. The attraction of the soft bodies comes first, from the dispersion between
//! the substituents and inert probes far away; their repulsion after it, from what the model atoms
//! lack when the probes are pushed against the substituents and in the complexes. The rows of
//! `species_parameters.csv` are the ligands.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use super::biasopt::{self, CutRequest, LEFT_OUT_FILE, SPECIES_FILE};
use super::optmain::{self, OptmainConfig};
use super::spec;
use crate::core_infra::json::JsonValue;
use crate::core_infra::log::Logger;
use crate::domain::{AtomId, Element, EvalRequest, MolecularSystem, SpinCharge, Units};
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::io::xyz::{read_xyz_file, write_xyz_file};
use crate::parameters::model_hessian::covalent_radius_2009_bohr;
use crate::pes::bias::{EllipsoidVariant, SoftBodies, SoftBody};
use crate::pes::dispersion::D3Bj;
use crate::pes::fragments::Fragment;
use crate::pes::registry::CalculatorRegistry;
use crate::workflow::bias_opt::SpeciesTable;
use crate::workflow::model_ligand::sterics::{self, Inert, Shape};
use crate::workflow::model_ligand::{
    attach, cut, find_cuts, lone_pair, part, probe, side_by_side, Cut, Model, BULK_PROBES,
    PAIR_PROBE, VACANT_PROBE,
};

/// The steric columns of the table: the arguments of `-aerpv2` (kJ/mol, Angstrom).
const STERIC: [&str; 8] = ["eps", "sxp", "sxm", "syp", "sym", "szp", "szm", "dist"];
/// Those of a soft body: the arguments of `-softbody` (carbon atoms, kJ/mol, kJ/mol,
/// (kJ/mol)^(1/2), Angstrom).
const SOFT: [&str; 7] = [
    "attraction",
    "repulsion",
    "agostic",
    "crowding",
    "dist",
    "ratio",
    "flat",
];
/// The distance of a soft body from the atom that stays (Angstrom).
const SOFT_DISTANCE: f64 = 2.5;
/// Weight of the lone pair (1/eV^2) against that of the interaction energies ((kcal/mol)^-2, 1).
const LONE_PAIR_WEIGHT: f64 = 100.0;
/// The inert probes of the soft bodies. The charges of the basis are closed within the ligand and
/// within the probe ([`closed`]).
const INERT_PROBES: [&str; 2] = ["Kr", "CH4"];
/// The rays from every bond to a substituent, over the whole sphere.
const RAYS: usize = 40;
/// What the best bodies leave of a ray of an inert probe and of a complex (kcal/mol, the root mean
/// squares over the phosphines of the built-in table). Each kind of data counts by the inverse of
/// its square, as maximum likelihood has it, and every ray once.
const RAY_ERROR: f64 = 0.45;
const COMPLEX_ERROR: f64 = 2.5;
/// How near the inert atom comes, in sums of van der Waals radii.
const CLOSENESS: [f64; 5] = [0.75, 0.85, 0.95, 1.1, 1.3];

struct Ligand {
    name: String,
    file: PathBuf,
    donor: Option<usize>,
    request: CutRequest,
}

/// How the bulk of the substituents is described.
#[derive(Clone, Copy)]
enum Sterics {
    None,
    Soft,
    Ovoid(Shape),
}

impl Sterics {
    fn columns(self) -> &'static [&'static str] {
        match self {
            Self::None => &[],
            Self::Soft => &SOFT,
            Self::Ovoid(_) => &STERIC,
        }
    }
}

struct Request {
    ligands: Vec<Ligand>,
    probes: Vec<String>,
    parameters: Vec<String>,
    /// Whether the complex with two of the ligands side by side is made.
    pair: bool,
    sterics: Sterics,
    inert: Vec<Inert>,
    directions: usize,
    /// The ratio of the axes of the soft bodies and their flatness where they are given.
    shape: [Option<f64>; 2],
}

fn texts(v: Option<&JsonValue>, default: &[&str], what: &str) -> MoptResult<Vec<String>> {
    match v {
        None => Ok(default.iter().map(|s| (*s).to_string()).collect()),
        Some(v) => v
            .as_string_vec()
            .ok_or_else(|| MoptError::config(format!("{what} is a list of texts"))),
    }
}

impl Request {
    fn read(v: &JsonValue, base: &Path) -> MoptResult<Self> {
        const KEYS: [&str; 11] = [
            "ligands",
            "donor",
            "bonds",
            "distance",
            "probes",
            "parameters",
            "sterics",
            "inert",
            "directions",
            "ratio",
            "flat",
        ];
        let object = v
            .as_object()
            .ok_or_else(|| MoptError::config("model_ligand is an object"))?;
        if let Some(unknown) = object.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(MoptError::config(format!(
                "model_ligand: unknown key '{unknown}' (the keys: {})",
                KEYS.join(", ")
            )));
        }
        let mut ligands = Vec::new();
        for (name, own) in v
            .get("ligands")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| {
                MoptError::config("model_ligand.ligands: {\"PMe3\": \"PMe3.xyz\", ...}")
            })?
        {
            let what = format!("model_ligand.ligands.{name}");
            let get = |key: &str| own.get(key).or_else(|| v.get(key));
            let file = own
                .as_str()
                .or_else(|| own.get("file").and_then(JsonValue::as_str))
                .ok_or_else(|| MoptError::config(format!("{what} needs a file")))?;
            let donor = match get("donor").map(JsonValue::as_usize) {
                None => None,
                Some(Some(k)) if k > 0 => Some(k - 1),
                Some(_) => {
                    return Err(MoptError::config(format!(
                        "{what}: donor is the number of an atom"
                    )))
                }
            };
            let mut cut = BTreeMap::new();
            for key in ["bonds", "distance"] {
                if let Some(x) = get(key) {
                    cut.insert(key.to_string(), x.clone());
                }
            }
            ligands.push(Ligand {
                name: name.clone(),
                file: base.join(file),
                donor,
                request: CutRequest::read(&JsonValue::Object(cut), &what)?,
            });
        }
        if ligands.is_empty() {
            return Err(MoptError::config("model_ligand.ligands is empty"));
        }
        let mut probes = texts(
            v.get("probes"),
            &["AuCl", "NiCO3", "Pd", "BH3"],
            "model_ligand.probes",
        )?;
        let named = probes.len();
        probes.retain(|p| !p.trim().eq_ignore_ascii_case(PAIR_PROBE));
        let pair = probes.len() < named;
        for name in &probes {
            probe(name)?;
        }
        let parameters = texts(
            v.get("parameters"),
            &["level", "potential"],
            "model_ligand.parameters",
        )?;
        for p in &parameters {
            crate::pes::native::gxtb::caps::CapParameter::named(p)?;
        }
        let sterics = match v.get("sterics").and_then(JsonValue::as_str) {
            None => Sterics::Soft,
            Some(s) if s.eq_ignore_ascii_case("soft") => Sterics::Soft,
            Some(s) if s.eq_ignore_ascii_case("none") => Sterics::None,
            Some(s) => Sterics::Ovoid(Shape::parse(s)?),
        };
        if matches!(sterics, Sterics::Soft) {
            for name in BULK_PROBES {
                if !probes.iter().any(|p| p.eq_ignore_ascii_case(name)) {
                    probes.push(name.to_string());
                }
            }
        }
        let soft = matches!(sterics, Sterics::Soft);
        let one = v.get("inert").and_then(JsonValue::as_str);
        let inert = match one {
            Some(name) => vec![Inert::named(name)?],
            None => texts(
                v.get("inert"),
                if soft { &INERT_PROBES } else { &["Ar"] },
                "model_ligand.inert",
            )?
            .iter()
            .map(|name| Inert::named(name))
            .collect::<MoptResult<_>>()?,
        };
        if !soft && (inert.len() != 1 || inert.iter().any(|p| p.elements.len() != 1)) {
            return Err(MoptError::config(
                "model_ligand.inert: ovoid potentials are fitted with one atom",
            ));
        }
        let axes = |key: &str| match v.get(key).map(JsonValue::as_f64) {
            None => Ok(None),
            Some(Some(r)) if r > 0.0 && soft => Ok(Some(r)),
            Some(_) => Err(MoptError::config(format!(
                "model_ligand.{key} is a ratio of the axes of the soft bodies (1 for ratio and for \
                 flat: spheres)"
            ))),
        };
        let shape = [axes("ratio")?, axes("flat")?];
        Ok(Self {
            ligands,
            probes,
            parameters,
            pair,
            sterics,
            inert,
            directions: v
                .get("directions")
                .and_then(JsonValue::as_usize)
                .unwrap_or(if soft { RAYS } else { 60 }),
            shape,
        })
    }
}

/// What the ligands are computed with.
struct Tools<'a> {
    common: &'a [String],
    registry: &'a CalculatorRegistry,
    log: &'a Logger,
}

impl Tools<'_> {
    fn config(&self, file: &Path, caps: Option<&str>) -> MoptResult<OptmainConfig> {
        self.config_with(file, caps, &[])
    }

    fn config_with(
        &self,
        file: &Path,
        caps: Option<&str>,
        further: &[String],
    ) -> MoptResult<OptmainConfig> {
        let mut args = vec![file.to_string_lossy().into_owned()];
        args.extend(self.common.iter().cloned());
        for setting in further {
            biasopt::add_calculator_setting(&mut args, setting.clone());
        }
        if let Some(caps) = caps {
            biasopt::add_calculator_setting(&mut args, format!("caps={caps}"));
        }
        OptmainConfig::from_args(&super::option::parser("optmain", spec::OPTMAIN).parse(&args)?)
    }

    /// `sys` optimized in `dir`; `None` where that does not converge.
    fn optimized(&self, sys: &MolecularSystem, dir: &Path) -> MoptResult<Option<MolecularSystem>> {
        std::fs::create_dir_all(dir)?;
        let file = dir.join("start.xyz");
        write_state(sys, &file)?;
        let runs = optmain::run_with(&self.config(&file, None)?, dir, None, self.registry)?;
        let run = runs
            .first()
            .ok_or_else(|| MoptError::calc("the optimization gave no result"))?;
        if run.interrupted {
            return Err(MoptError::interrupted(
                "run_biasopt: the optimization of a ligand was stopped by its user",
            ));
        }
        Ok(run
            .summary
            .as_ref()
            .filter(|_| run.converged)
            .map(|s| s.system.clone()))
    }

    /// The energies of the structures `all` (of the same atoms), in Hartree.
    fn energies(&self, all: &[MolecularSystem], caps: Option<&str>) -> MoptResult<Vec<f64>> {
        self.energies_with(all, caps, &[])
    }

    /// The same with further settings of the calculator.
    fn energies_with(
        &self,
        all: &[MolecularSystem],
        caps: Option<&str>,
        further: &[String],
    ) -> MoptResult<Vec<f64>> {
        let size = all.len().div_ceil(4).max(1);
        let parts = all
            .par_chunks(size)
            .map(|chunk| {
                let config = self.config_with(Path::new("-"), caps, further)?;
                let mut out = Vec::with_capacity(chunk.len());
                if let Some(first) = chunk.first() {
                    let calc = self.registry.create(
                        &config.calculator,
                        &config.calculator_options,
                        first,
                    )?;
                    for sys in chunk {
                        let e = calc.evaluate(sys, &EvalRequest::ENERGY_ONLY)?;
                        out.push(e.energy.value());
                    }
                }
                Ok(out)
            })
            .collect::<MoptResult<Vec<Vec<f64>>>>()?;
        Ok(parts.concat())
    }

    /// The dispersion energy between the atoms `metal` of `sys` and the others (Hartree).
    fn dispersion(&self, sys: &MolecularSystem, metal: &[usize]) -> MoptResult<f64> {
        let config = self.config(Path::new("-"), None)?;
        let calc = self
            .registry
            .create(&config.calculator, &config.calculator_options, sys)?;
        let fragment = |atoms, spin_charge| Fragment {
            atoms,
            spin_charge,
            beta: false,
        };
        let ligand = (0..sys.n_atoms()).filter(|a| !metal.contains(a)).collect();
        let parts = [
            fragment(ligand, sys.spin_charge),
            fragment(metal.to_vec(), SpinCharge::default()),
        ];
        Ok(calc
            .interaction_terms(sys, &parts)?
            .ok_or_else(|| {
                MoptError::unsupported("model_ligand: the calculator does not divide its energy")
            })?
            .parts
            .dispersion)
    }

    fn energy(&self, sys: &MolecularSystem) -> MoptResult<f64> {
        self.energies(std::slice::from_ref(sys), None)?
            .first()
            .copied()
            .ok_or_else(|| MoptError::calc("no energy"))
    }
}

/// `sys` with its charge and multiplicity in the second line.
fn write_state(sys: &MolecularSystem, file: &Path) -> MoptResult<()> {
    let x = sys.coords_flat_bohr();
    let mut text = format!(
        "{}\n{} {}\n",
        sys.n_atoms(),
        sys.spin_charge.charge,
        sys.spin_charge.multiplicity
    );
    for a in 0..sys.n_atoms() {
        let p = [0, 1, 2].map(|k| x[3 * a + k] * Units::BOHR_TO_ANGSTROM);
        let _ = writeln!(
            text,
            "{} {:.12} {:.12} {:.12}",
            sys.elements[a].symbol(),
            p[0],
            p[1],
            p[2]
        );
    }
    std::fs::write(file, text)?;
    Ok(())
}

/// The atoms `atoms` as an option names them.
fn named(atoms: &[usize]) -> String {
    atoms
        .iter()
        .map(|a| (a + 1).to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn text(s: impl Into<String>) -> JsonValue {
    JsonValue::String(s.into())
}

fn object<const N: usize>(items: [(&str, JsonValue); N]) -> JsonValue {
    JsonValue::Object(items.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// The donor of a ligand: the atom given, or its only P, As, N, S, or Se atom.
fn donor_of(sys: &MolecularSystem, given: Option<usize>) -> MoptResult<usize> {
    if let Some(d) = given {
        return if d < sys.n_atoms() {
            Ok(d)
        } else {
            Err(MoptError::config(format!("there is no atom {}", d + 1)))
        };
    }
    let found: Vec<usize> = (0..sys.n_atoms())
        .filter(|&a| matches!(sys.elements[a].atomic_number(), 7 | 15 | 16 | 33 | 34))
        .collect();
    match found.as_slice() {
        [one] => Ok(*one),
        _ => Err(MoptError::config(
            "the atom that binds the metal is not clear: give donor",
        )),
    }
}

/// A complex of the real ligand: its structure, the ligand in it, the probe in it.
struct Complex {
    name: String,
    whole: MolecularSystem,
    ligand: MolecularSystem,
    metal: MolecularSystem,
}

/// The complexes with the probes; one that does not converge or falls apart is left out.
fn complexes(
    tools: &Tools<'_>,
    free: &MolecularSystem,
    donor: usize,
    probes: &[String],
    dir: &Path,
) -> MoptResult<Vec<Complex>> {
    let n = free.n_atoms();
    let mut out = Vec::new();
    for name in probes {
        let start = attach(free, donor, &probe(name)?)?;
        let Some(whole) = tools
            .optimized(&start, &dir.join(format!("complex_{name}")))
            .context(format!("the complex with {name}"))?
        else {
            tools.log.warn(&format!(
                "the complex with {name} did not converge and is left out"
            ));
            continue;
        };
        let x = whole.coords_flat_bohr();
        let r = (0..3)
            .map(|k| (x[3 * n + k] - x[3 * donor + k]).powi(2))
            .sum::<f64>()
            .sqrt();
        let bond = covalent_radius_2009_bohr(whole.elements[donor])
            + covalent_radius_2009_bohr(whole.elements[n]);
        if r > 1.35 * bond {
            tools.log.warn(&format!(
                "the complex with {name} came apart ({:.2} Angstrom) and is left out",
                r * Units::BOHR_TO_ANGSTROM
            ));
            continue;
        }
        out.push(Complex {
            name: probe(name)?.0.to_string(),
            ligand: part(&whole, 0..n, free.spin_charge)?,
            metal: part(&whole, n..whole.n_atoms(), SpinCharge::default())?,
            whole,
        });
    }
    if out.is_empty() {
        return Err(MoptError::calc("no complex of the ligand was found"));
    }
    Ok(out)
}

/// The settings of the fit of a ligand, an input of `run_biasopt` like any other.
#[allow(clippy::too_many_arguments)]
fn fit_settings(
    tools: &Tools<'_>,
    request: &Request,
    name: &str,
    free: &MolecularSystem,
    donor: usize,
    cuts: &[Cut],
    distance: Option<f64>,
    all: &[Complex],
    dir: &Path,
) -> MoptResult<JsonValue> {
    let kcal = Units::HARTREE_TO_KCAL_MOL;
    let mut structures = BTreeMap::new();
    let mut targets = Vec::new();
    let mut add = |label: &str, sys: &MolecularSystem| -> MoptResult<Model> {
        let model = cut(sys, cuts, distance)?;
        let file = format!("{label}.xyz");
        write_state(&model.system, &dir.join(&file))?;
        let mut own = BTreeMap::from([
            ("file".to_string(), text(file)),
            ("fixed".to_string(), JsonValue::Bool(true)),
            (
                "caps".to_string(),
                JsonValue::Array(vec![text(named(&model.caps))]),
            ),
        ]);
        if label == "free" {
            let at = model.atom(donor).ok_or_else(|| {
                MoptError::config("the atom that binds the metal is in a substituent")
            })?;
            own.insert("lone_pair".to_string(), JsonValue::Number((at + 1) as f64));
        }
        structures.insert(label.to_string(), JsonValue::Object(own));
        Ok(model)
    };
    add("free", free)?;
    let config = tools.config(Path::new("-"), None)?;
    let calc = tools
        .registry
        .create(&config.calculator, &config.calculator_options, free)?;
    let orbitals = calc.orbitals(free)?.ok_or_else(|| {
        MoptError::unsupported("model_ligand: the calculator hands out no orbitals")
    })?;
    let level = orbitals.alpha.energies[lone_pair(&orbitals, donor)?];
    targets.push(object([
        ("expression", text("LP_free/ev")),
        ("value", JsonValue::Number(level * Units::HARTREE_TO_EV)),
        ("weight", JsonValue::Number(LONE_PAIR_WEIGHT)),
    ]));
    for c in all
        .iter()
        .filter(|c| !BULK_PROBES.contains(&c.name.as_str()))
    {
        let small = add(&format!("c_{}", c.name), &c.whole)?;
        add(&format!("l_{}", c.name), &c.ligand)?;
        let metal = tools.energy(&c.metal)?;
        // The dispersion that the substituents have with the metal beyond that of hydrogen atoms.
        let of_metal: Vec<usize> = (c.ligand.n_atoms()..c.whole.n_atoms()).collect();
        let in_model: Vec<usize> = of_metal.iter().filter_map(|&a| small.atom(a)).collect();
        let bulk =
            tools.dispersion(&c.whole, &of_metal)? - tools.dispersion(&small.system, &in_model)?;
        let value = (tools.energy(&c.whole)? - tools.energy(&c.ligand)? - metal - bulk) * kcal;
        targets.push(object([
            (
                "expression",
                text(format!(
                    "(E_c_{0} - E_l_{0} - ({metal:.12}))/kcalmol",
                    c.name
                )),
            ),
            ("value", JsonValue::Number(value)),
        ]));
    }
    let mut kind = BTreeMap::from([("atoms".to_string(), text(""))]);
    let mut parameters = BTreeMap::new();
    for p in &request.parameters {
        let own = crate::pes::native::gxtb::caps::CapParameter::named(p)?;
        kind.insert(p.clone(), text(format!("{{{p}}}")));
        let (at, low, high) = if own.neutral() > 0.0 {
            (1.0, 0.2, 5.0)
        } else {
            (0.0, -1.5, 1.5)
        };
        parameters.insert(
            p.clone(),
            object([
                ("value", JsonValue::Number(at)),
                ("lower", JsonValue::Number(low)),
                ("upper", JsonValue::Number(high)),
            ]),
        );
    }
    Ok(object([
        (
            "optmain",
            JsonValue::Array(tools.common.iter().map(text).collect()),
        ),
        ("structures", JsonValue::Object(structures)),
        ("caps", JsonValue::Array(vec![JsonValue::Object(kind)])),
        // The energies of the complexes are known to about 1e-5 kcal/mol, and the sum of squares
        // no better.
        (
            "optimizer",
            object([
                ("tolerance", JsonValue::Number(0.02)),
                ("mu_min", JsonValue::Number(1e-3)),
            ]),
        ),
        ("parameters", JsonValue::Object(parameters)),
        (
            "training",
            JsonValue::Object(BTreeMap::from([(
                name.to_string(),
                object([("targets", JsonValue::Array(targets))]),
            )])),
        ),
    ]))
}

/// The settings of g-xTB that close the charges of its basis within the first `n` atoms and within
/// the `probe` atoms behind them. Without them the model lets charge flow between molecules that do
/// not touch, and a small closed-shell probe is attracted at 6 to 10 Angstrom by up to 1 kcal/mol,
/// where dispersion has nearly nothing left.
fn closed(n: usize, probe: usize, charge: i32) -> [String; 3] {
    let last = if probe > 1 {
        format!("{}-{}", n + 1, n + probe)
    } else {
        (n + 1).to_string()
    };
    [
        "eeqbc=fragment".to_string(),
        format!("eeqbc_fragments=1-{n}/{last}"),
        format!("eeqbc_fragment_charges={charge},0"),
    ]
}

/// `sys` with the atoms of an inert probe at `places` behind it.
fn with_probe(
    sys: &MolecularSystem,
    probe: &Inert,
    places: &[[f64; 3]],
) -> MoptResult<MolecularSystem> {
    let mut elements = sys.elements.clone();
    elements.extend(probe.elements.iter().copied());
    let x = sys.coords_flat_bohr();
    let flat: Vec<f64> = x
        .iter()
        .copied()
        .chain(places.iter().flatten().copied())
        .collect();
    MolecularSystem::from_flat_bohr(
        elements,
        &faer::Col::from_fn(flat.len(), |i| flat[i]),
        sys.spin_charge,
        None,
    )
}

/// The interaction of an inert probe with a rigid molecule in the structures `all`, whose first `n`
/// atoms are the molecule, in Hartree.
fn meeting(
    tools: &Tools<'_>,
    all: &[MolecularSystem],
    n: usize,
    caps: Option<&str>,
) -> MoptResult<Vec<f64>> {
    let Some(first) = all.first() else {
        return Ok(Vec::new());
    };
    // The probe far away is the zero.
    let x = first.coords_flat_bohr();
    let away = MolecularSystem::from_flat_bohr(
        first.elements.clone(),
        &faer::Col::from_fn(x.nrows(), |i| {
            x[i] + if i >= 3 * n && i % 3 == 0 { 400.0 } else { 0.0 }
        }),
        first.spin_charge,
        None,
    )?;
    let systems: Vec<MolecularSystem> = all.iter().cloned().chain([away]).collect();
    let further = closed(n, first.n_atoms() - n, first.spin_charge.charge);
    let e = tools.energies_with(&systems, caps, &further)?;
    let zero = e.last().copied().unwrap_or(0.0);
    Ok(e[..all.len()].iter().map(|v| v - zero).collect())
}

/// The interaction of the inert atom with the rigid `sys` at `places`, in Hartree.
fn around(
    tools: &Tools<'_>,
    sys: &MolecularSystem,
    inert: Element,
    places: &[[f64; 3]],
    caps: Option<&str>,
) -> MoptResult<Vec<f64>> {
    // The atom far away is the zero.
    let far = [400.0, 0.0, 0.0];
    let x = sys.coords_flat_bohr();
    let mut elements = sys.elements.clone();
    elements.push(inert);
    let all = places
        .iter()
        .chain(std::iter::once(&far))
        .map(|p| {
            let flat: Vec<f64> = x.iter().copied().chain(*p).collect();
            MolecularSystem::from_flat_bohr(
                elements.clone(),
                &faer::Col::from_fn(flat.len(), |i| flat[i]),
                sys.spin_charge,
                None,
            )
        })
        .collect::<MoptResult<Vec<_>>>()?;
    let e = tools.energies(&all, caps)?;
    let zero = e.last().copied().unwrap_or(0.0);
    Ok(e[..places.len()].iter().map(|v| v - zero).collect())
}

/// The steric constants of the ligand (the columns [`STERIC`]), with the files of the map.
#[allow(clippy::too_many_arguments)]
fn steric(
    tools: &Tools<'_>,
    request: &Request,
    shape: Shape,
    free: &MolecularSystem,
    donor: usize,
    cuts: &[Cut],
    model: &Model,
    caps: &str,
    dir: &Path,
) -> MoptResult<(Vec<f64>, f64)> {
    let (kcal, a) = (Units::HARTREE_TO_KCAL_MOL, Units::BOHR_TO_ANGSTROM);
    let x = free.coords_flat_bohr();
    let u = crate::workflow::model_ligand::free_direction(free, donor)?;
    let inert = request
        .inert
        .first()
        .and_then(|p| p.elements.first())
        .copied()
        .ok_or_else(|| MoptError::config("model_ligand.inert is empty"))?;
    let metal = [0, 1, 2].map(|k| x[3 * donor + k] + 4.3 * u[k]);
    let places = sterics::points(
        free,
        cuts,
        Some(metal),
        inert,
        request.directions,
        &CLOSENESS,
    );
    let real = around(tools, free, inert, &places, None)?;
    let left = around(tools, &model.system, inert, &places, Some(caps))?;
    let missing: Vec<f64> = real.iter().zip(&left).map(|(r, m)| r - m).collect();
    let bonds: Vec<[usize; 2]> = cuts
        .iter()
        .zip(&model.caps)
        .map(|(c, &cap)| {
            model
                .atom(c.kept)
                .map(|k| [k, cap])
                .ok_or_else(|| MoptError::config("a cut at an atom that is gone"))
        })
        .collect::<MoptResult<_>>()?;
    let weights: f64 = missing.iter().map(|e| sterics::weight(*e).powi(2)).sum();
    let without = (missing
        .iter()
        .map(|e| (sterics::weight(*e) * e).powi(2))
        .sum::<f64>()
        / weights)
        .sqrt()
        * kcal;
    let mut table =
        format!("shape,rms_kcal_mol,iterations\nnone (model atoms alone),{without:.4},0\n");
    let mut found = None;
    for own in [Shape::Sphere, Shape::Spheroid, Shape::Ovoid] {
        let fit = sterics::fit(
            &model.system,
            &bonds,
            inert,
            &places,
            &missing,
            sterics::extent(free, cuts),
            own,
            EllipsoidVariant::Uff,
        )?;
        let _ = writeln!(
            table,
            "{},{:.4},{}",
            own.name(),
            fit.error * kcal,
            fit.iterations
        );
        if own == shape {
            found = Some(fit);
        }
    }
    std::fs::write(dir.join("steric_shapes.csv"), table)?;
    let fit = found.ok_or_else(|| MoptError::calc("sterics: no fit"))?;
    let mut map = String::from(
        "x_angstrom,y_angstrom,z_angstrom,real_kcal_mol,model_kcal_mol,missing_kcal_mol,\
         ovoids_kcal_mol\n",
    );
    for (k, p) in places.iter().enumerate() {
        let _ = writeln!(
            map,
            "{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5}",
            p[0] * a,
            p[1] * a,
            p[2] * a,
            real[k] * kcal,
            left[k] * kcal,
            missing[k] * kcal,
            fit.energies[k] * kcal
        );
    }
    std::fs::write(dir.join("steric_map.csv"), map)?;
    let mut out = vec![fit.ovoid.eps * Units::HARTREE_TO_KJ_MOL];
    out.extend(fit.ovoid.sigma.map(|s| s * a));
    out.push(fit.ovoid.distance * a);
    tools.log.info(&format!(
        "sterics: {} places, {without:.2} kcal/mol without and {:.2} with the potential (weighted \
         root mean square)",
        places.len(),
        fit.error * kcal
    ));
    Ok((out, fit.error * kcal))
}

/// The model of a complex with `ligands` times the real ligand in front of the metal, and what its
/// bodies need to know.
struct Bodies {
    model: Model,
    /// The atom that stays, the model atom, and the atoms of the same ligand.
    bonds: Vec<(usize, usize, Vec<AtomId>)>,
    /// The wide side of every substituent.
    faces: Vec<Option<[f64; 3]>>,
    metal: Option<usize>,
}

impl Bodies {
    /// `cuts` are those of a ligand of `n` atoms.
    fn new(
        whole: &MolecularSystem,
        cuts: &[Cut],
        n: usize,
        ligands: usize,
        distance: Option<f64>,
    ) -> MoptResult<Self> {
        let all: Vec<Cut> = (0..ligands)
            .flat_map(|k| {
                cuts.iter().map(move |c| Cut {
                    kept: c.kept + k * n,
                    first: c.first + k * n,
                    group: c.group.iter().map(|a| a + k * n).collect(),
                })
            })
            .collect();
        let model = cut(whole, &all, distance)?;
        let mut bonds = Vec::new();
        for k in 0..ligands {
            let own = k * cuts.len()..(k + 1) * cuts.len();
            let ligand: Vec<AtomId> = (k * n..(k + 1) * n)
                .filter_map(|a| model.atom(a))
                .chain(model.caps[own.clone()].iter().copied())
                .map(AtomId::new)
                .collect();
            for i in own {
                let root = model
                    .atom(all[i].kept)
                    .ok_or_else(|| MoptError::config("a cut at an atom that is gone"))?;
                bonds.push((root, model.caps[i], ligand.clone()));
            }
        }
        let metal = model.atom(ligands * n);
        let x = whole.coords_flat_bohr();
        let at = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
        let faces = all
            .iter()
            .map(|c| sterics::wide_side(&at, c.kept, c.first, &c.group))
            .collect();
        Ok(Self {
            model,
            bonds,
            faces,
            metal,
        })
    }

    /// The energy of the bodies (Hartree) with the four strengths `x` in the units of [`SOFT`] and
    /// the `shape` (the ratio of the axes and the flatness). A flat body has its face where the
    /// real substituent has it.
    fn energy(&self, x: [f64; 4], shape: [f64; 2], vacant: bool) -> f64 {
        let kj = Units::KJ_MOL_TO_HARTREE;
        let bodies = self
            .bonds
            .iter()
            .zip(&self.faces)
            .map(|((root, cap, ligand), face)| SoftBody {
                root: AtomId::new(*root),
                axis_atom: AtomId::new(*cap),
                attraction: x[0],
                repulsion: x[1] * kj,
                agostic: x[2] * kj,
                crowding: x[3] * kj.sqrt(),
                distance: SOFT_DISTANCE * Units::ANGSTROM_TO_BOHR,
                ratio: shape[0],
                flat: shape[1],
                face: *face,
                off_targets: ligand.clone(),
                metals: self
                    .metal
                    .filter(|_| vacant)
                    .map(AtomId::new)
                    .into_iter()
                    .collect(),
            })
            .collect();
        SoftBodies::new(&self.model.system.elements, bodies).value(&self.model.system)
    }

    /// The energy of the model with the model atoms of `kind` (`@level=...`).
    fn of_model(&self, tools: &Tools<'_>, kind: &str) -> MoptResult<f64> {
        let caps = format!("{}@{kind}", named(&self.model.caps));
        let e = tools.energies(std::slice::from_ref(&self.model.system), Some(&caps))?;
        e.first()
            .copied()
            .ok_or_else(|| MoptError::calc("no energy of the model"))
    }
}

/// The strengths of the bodies of a ligand.
struct Fitted {
    /// The columns [`SOFT`].
    constants: Vec<f64>,
    /// The root mean square of what is left (kcal/mol).
    error: f64,
    /// Attraction, repulsion, agostic attraction, ratio and flatness without a part of the data each.
    left_out: Vec<[f64; 5]>,
}

/// What the bodies are fitted to: a complex, or a place of an inert probe.
struct Datum {
    bodies: Bodies,
    vacant: bool,
    /// What the model atoms lack (Hartree).
    missing: f64,
    /// The part of dispersion in it (Hartree), at a far place.
    dispersion: Option<f64>,
    /// Whether it tells the repulsion.
    near: bool,
    weight: f64,
    /// The part of the data it is left out with: a quarter of the rays, or the complex alone.
    group: usize,
}

/// The strengths and the shape for the data `all`; a number of the shape that is given in `fixed` stays.
/// The error is in (kcal/mol)^2 over the variances.
fn fit_bodies(all: &[&Datum], fixed: [Option<f64>; 2]) -> MoptResult<sterics::Found> {
    let rows = |shape: [f64; 2]| -> Vec<[f64; 3]> {
        all.par_iter()
            .map(|d| {
                let of = |x: [f64; 4]| d.bodies.energy(x, shape, d.vacant);
                [
                    of([1.0, 0.0, 0.0, 0.0]),
                    of([0.0, 1.0, 0.0, 0.0]),
                    of([0.0, 0.0, 1.0, 0.0]),
                ]
            })
            .collect()
    };
    let missing: Vec<f64> = all.iter().map(|d| d.missing).collect();
    let weights: Vec<f64> = all
        .iter()
        .map(|d| d.weight * Units::HARTREE_TO_KCAL_MOL)
        .collect();
    let dispersion: Vec<Option<f64>> = all.iter().map(|d| d.dispersion).collect();
    let near: Vec<bool> = all.iter().map(|d| d.near).collect();
    let wanted = sterics::Wanted {
        missing: &missing,
        weights: &weights,
        dispersion: &dispersion,
        near: &near,
    };
    sterics::with_shape(&rows, &wanted, fixed)
}

/// The shapes that are compared: a sphere, an ellipsoid round about the bond, and a flat one, as far as
/// `given` leaves them open. Each number of the shape that is fitted counts two (Akaike's
/// criterion), so that a shape is taken only where the data ask for it. The table of the shapes goes
/// to `steric_shapes.csv`. Returns the best and what of its shape is fixed.
fn best_shape(
    tools: &Tools<'_>,
    all: &[&Datum],
    given: [Option<f64>; 2],
    dir: &Path,
) -> MoptResult<(sterics::Found, [Option<f64>; 2])> {
    let round = [given[0].or(Some(1.0)), given[1].or(Some(1.0))];
    let mut kinds = vec![("sphere", round)];
    if given[0].is_none() {
        kinds.push(("ellipsoid", [None, round[1]]));
    }
    if given[1].is_none() {
        kinds.push(("flat ellipsoid", [given[0], None]));
    }
    if given != [None, None] {
        kinds[0].0 = "given";
    }
    let mut table = String::from(
        "shape,fitted_numbers,sum_of_squares,criterion,attraction,repulsion,agostic,ratio,flat\n",
    );
    let mut best: Option<(f64, &str, sterics::Found, [Option<f64>; 2])> = None;
    for (name, fixed) in kinds {
        let found = fit_bodies(all, fixed)?;
        let numbers = fixed.iter().filter(|v| v.is_none()).count();
        let criterion = found.error + 2.0 * numbers as f64;
        let [q, a, g] = found.strengths;
        let _ = writeln!(
            table,
            "{name},{numbers},{:.4},{criterion:.4},{q:.6},{a:.6},{g:.6},{:.4},{:.4}",
            found.error, found.shape[0], found.shape[1]
        );
        if best.as_ref().is_none_or(|b| criterion < b.0) {
            best = Some((criterion, name, found, fixed));
        }
    }
    std::fs::write(dir.join("steric_shapes.csv"), table)?;
    let (_, name, found, fixed) =
        best.ok_or_else(|| MoptError::calc("sterics: no shape to try"))?;
    tools.log.info(&format!(
        "sterics: the shape is: {name}, ratio of the axes {:.2}, flatness {:.2} (the comparison is in \
         steric_shapes.csv)",
        found.shape[0], found.shape[1]
    ));
    let edges = [sterics::RATIOS, sterics::FLATS];
    for (c, what) in ["ratio of the axes", "flatness"].iter().enumerate() {
        let v = found.shape[c];
        if fixed[c].is_none() && !(edges[c].0 * 1.02..edges[c].1 / 1.02).contains(&v) {
            tools.log.warn(&format!(
                "sterics: the {what} stays at the edge of its range ({v:.2}): the data do not tell it"
            ));
        }
    }
    Ok((found, fixed))
}

/// A probe from this closeness on (in sums of the van der Waals radii) tells the attraction, ...
const FAR: f64 = 1.3;
/// ... and up to this one the repulsion.
const NEAR: f64 = 1.1;

/// The D3 dispersion between the probe, the last `m` atoms, and the rest of `whole` (Hartree). It has no
/// charges, unlike D4, whose coefficients change with them at any distance.
fn dispersion(whole: &MolecularSystem, m: usize) -> MoptResult<f64> {
    let energy = |sys: &MolecularSystem| -> MoptResult<f64> {
        Ok(D3Bj::PBE.evaluate(sys, false)?.energy.value())
    };
    let n = whole.n_atoms() - m;
    let state = SpinCharge::default();
    Ok(energy(whole)?
        - energy(&part(whole, 0..n, state)?)?
        - energy(&part(whole, n..n + m, state)?)?)
}

/// Leave in the log where the heavy atoms of every substituent of `free` have their centre: the numbers
/// of a ligand belong to the conformer they were determined with.
fn describe_substituents(tools: &Tools<'_>, free: &MolecularSystem, cuts: &[Cut]) {
    let x = free.coords_flat_bohr();
    let at = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
    let centres: Vec<String> = cuts
        .iter()
        .map(|c| {
            let heavy: Vec<usize> = c
                .group
                .iter()
                .copied()
                .filter(|&a| a == c.first || free.elements[a] != Element::H)
                .collect();
            let [along, off] = sterics::centre_of_group(&at, c.kept, c.first, &heavy)
                .map(|v| v * Units::BOHR_TO_ANGSTROM);
            format!("{along:.2} and {off:.2}")
        })
        .collect();
    tools.log.info(&format!(
        "sterics: centres of the substituents along their bonds and off them (Angstrom): {}; the numbers \
         belong to this conformer, and a body sits on the bond, so that one with small second values is \
         described best",
        centres.join(", ")
    ));
}

/// How many parts the rays of the inert probes are left out in.
const PARTS: usize = 4;

/// The data of the inert probes, with the table of the places.
#[allow(clippy::too_many_arguments)]
fn against_probes(
    tools: &Tools<'_>,
    request: &Request,
    free: &MolecularSystem,
    donor: usize,
    cuts: &[Cut],
    distance: Option<f64>,
    kind: &str,
    dir: &Path,
) -> MoptResult<Vec<Datum>> {
    let kcal = Units::HARTREE_TO_KCAL_MOL;
    let front = crate::workflow::model_ligand::free_direction(free, donor)?;
    let n = free.n_atoms();
    let mut out = Vec::new();
    let mut table = String::from(
        "probe,ray,closeness,donor_distance_angstrom,real_kcal_mol,model_atoms_kcal_mol,\
         missing_dispersion_kcal_mol\n",
    );
    let p = free.position(AtomId::new(donor)).value();
    for probe in &request.inert {
        let places = sterics::seen_from_metal(
            free,
            cuts,
            donor,
            front,
            probe,
            SOFT_DISTANCE * Units::ANGSTROM_TO_BOHR,
            request.directions,
        );
        let rays = places.last().map_or(0, |p| p.ray + 1);
        if rays < 2 * PARTS {
            return Err(MoptError::calc(format!(
                "sterics: only {rays} rays of {} reach the substituents on the side of the metal \
                 (more model_ligand.directions give more)",
                probe.name
            )));
        }
        let whole = places
            .iter()
            .map(|p| with_probe(free, probe, &p.atoms))
            .collect::<MoptResult<Vec<_>>>()?;
        // The probe stays behind all atoms of the model ligand, as behind those of the real one.
        let bodies = places
            .iter()
            .map(|p| {
                let mut b = Bodies::new(free, cuts, n, 1, distance)?;
                b.model.system = with_probe(&b.model.system, probe, &p.atoms)?;
                Ok(b)
            })
            .collect::<MoptResult<Vec<_>>>()?;
        let Some(first) = bodies.first() else {
            continue;
        };
        let caps = format!("{}@{kind}", named(&first.model.caps));
        let models: Vec<MolecularSystem> = bodies.iter().map(|b| b.model.system.clone()).collect();
        let real = meeting(tools, &whole, n, None)?;
        let left = meeting(
            tools,
            &models,
            models[0].n_atoms() - probe.elements.len(),
            Some(&caps),
        )?;
        for (k, own) in bodies.into_iter().enumerate() {
            let place = &places[k];
            let on_ray = places.iter().filter(|p| p.ray == place.ray).count();
            let d = (0..3)
                .map(|q| (place.atoms[0][q] - p[q]).powi(2))
                .sum::<f64>()
                .sqrt();
            let m = probe.elements.len();
            let lost = dispersion(&whole[k], m)? - dispersion(&own.model.system, m)?;
            let _ = writeln!(
                table,
                "{},{},{},{:.3},{:.4},{:.4},{:.4}",
                probe.name,
                place.ray + 1,
                place.closeness,
                d * Units::BOHR_TO_ANGSTROM,
                real[k] * kcal,
                left[k] * kcal,
                lost * kcal
            );
            out.push(Datum {
                bodies: own,
                vacant: false,
                missing: real[k] - left[k],
                dispersion: (place.closeness > FAR).then_some(lost),
                near: place.closeness < NEAR,
                weight: sterics::weight(real[k]) / (RAY_ERROR * (on_ray as f64).sqrt()),
                group: place.ray % PARTS,
            });
        }
    }
    std::fs::write(dir.join("inert_probes.csv"), table)?;
    Ok(out)
}

/// The strengths of the soft body of every substituent (the columns [`SOFT`]): what the inert
/// probes meet, and what the energies of the complexes `all` from the real ligand and the metal
/// have, beyond the model ligand at the same places, fitted by bodies on the bonds of the model; and
/// what is still missing where two of the ligands are side by side (`pair`).
#[allow(clippy::too_many_arguments)]
fn soft(
    tools: &Tools<'_>,
    request: &Request,
    free: &MolecularSystem,
    donor: usize,
    cuts: &[Cut],
    distance: Option<f64>,
    kind: &str,
    all: &[Complex],
    pair: Option<&MolecularSystem>,
    dir: &Path,
) -> MoptResult<Fitted> {
    let kcal = Units::HARTREE_TO_KCAL_MOL;
    let n = free.n_atoms();
    let zero =
        tools.energy(free)? - Bodies::new(free, cuts, n, 1, distance)?.of_model(tools, kind)?;
    describe_substituents(tools, free, cuts);
    let mut data = against_probes(tools, request, free, donor, cuts, distance, kind, dir)?;
    let places = data.len();
    for (k, c) in all.iter().enumerate() {
        let bodies = Bodies::new(&c.whole, cuts, n, 1, distance)?;
        data.push(Datum {
            missing: tools.energy(&c.whole)? - bodies.of_model(tools, kind)? - zero,
            dispersion: None,
            near: true,
            bodies,
            vacant: is_vacant(c),
            weight: 1.0 / COMPLEX_ERROR,
            group: PARTS + k,
        });
    }
    if !all.iter().any(is_vacant) {
        tools.log.warn(
            "sterics: there is no complex with a vacant site, and the attraction to one stays zero",
        );
    }
    let whole: Vec<&Datum> = data.iter().collect();
    let (found, fixed) = best_shape(tools, &whole, request.shape, dir)?;
    let (shape, x) = (found.shape, found.strengths);
    // How much the constants depend on the data that were chosen (the jackknife). The complex
    // with a vacant site stays: nothing else tells the attraction to one.
    let mut others = Vec::new();
    for k in (0..PARTS + all.len()).filter(|&k| k < PARTS || !is_vacant(&all[k - PARTS])) {
        let own: Vec<&Datum> = data.iter().filter(|d| d.group != k).collect();
        let part = fit_bodies(&own, fixed)?;
        let x = part.strengths;
        others.push([x[0], x[1], x[2], part.shape[0], part.shape[1]]);
    }
    let spread = [0, 1, 2, 3, 4].map(|c| {
        let n = others.len() as f64;
        let mean = others.iter().map(|o| o[c]).sum::<f64>() / n.max(1.0);
        let square: f64 = others.iter().map(|o| (o[c] - mean).powi(2)).sum();
        ((n - 1.0).max(0.0) / n.max(1.0) * square).sqrt()
    });
    let with = [x[0], x[1], x[2], 0.0];
    let mut table = String::from("complex,missing_kcal_mol,bodies_kcal_mol\n");
    // Weighted sums of squares of the places and those of the complexes: without and with the bodies.
    let mut sums = [[0.0_f64; 2]; 2];
    let mut share = 0.0;
    for (k, d) in data.iter().enumerate() {
        let have = d.bodies.energy(with, shape, d.vacant);
        let (of, w) = if k < places {
            // The weight of a place without that of its ray.
            let own = d.weight * RAY_ERROR;
            share += own * own;
            (0, own)
        } else {
            let _ = writeln!(
                table,
                "{},{:.4},{:.4}",
                all[k - places].name,
                d.missing * kcal,
                have * kcal
            );
            (1, 1.0)
        };
        sums[of][0] += (w * d.missing).powi(2);
        sums[of][1] += (w * (have - d.missing)).powi(2);
    }
    let mut crowding = 0.0;
    if let Some(whole) = pair {
        let own = Bodies::new(whole, cuts, n, 2, distance)?;
        let want = tools.energy(whole)? - own.of_model(tools, kind)? - 2.0 * zero;
        let without = own.energy([x[0], x[1], 0.0, 0.0], shape, false);
        // The square of the crowding is linear in the energy.
        let unit = own.energy([0.0, 0.0, 0.0, 1.0], shape, false);
        if unit > 0.0 {
            crowding = ((want - without) / unit).max(0.0).sqrt();
        }
        let _ = writeln!(
            table,
            "{PAIR_PROBE},{:.4},{:.4}",
            want * kcal,
            (without + crowding * crowding * unit) * kcal
        );
    }
    std::fs::write(dir.join("steric_fit.csv"), table)?;
    let of_places = |s: f64| (s / share.max(f64::MIN_POSITIVE)).sqrt() * kcal;
    let of_complexes = |s: f64| (s / all.len().max(1) as f64).sqrt() * kcal;
    tools.log.info(&format!(
        "sterics: attraction {:.2} carbon atoms, repulsion {:.3} kJ/mol, attraction to a vacant \
         site {:.2} kJ/mol, crowding {crowding:.2} (kJ/mol)^(1/2); standard errors when a part of \
         the data is left out: {:.2}, {:.3}, {:.2}, ratio of the axes {:.2}, flatness {:.2}",
        x[0], x[1], x[2], spread[0], spread[1], spread[2], spread[3], spread[4]
    ));
    tools.log.info(&format!(
        "sterics: root mean square without and with the bodies: {places} places of inert probes \
         {:.2} and {:.2} kcal/mol (weighted), {} complexes {:.2} and {:.2} kcal/mol",
        of_places(sums[0][0]),
        of_places(sums[0][1]),
        all.len(),
        of_complexes(sums[1][0]),
        of_complexes(sums[1][1])
    ));
    Ok(Fitted {
        constants: vec![
            x[0],
            x[1],
            x[2],
            crowding,
            SOFT_DISTANCE,
            shape[0],
            shape[1],
        ],
        error: of_complexes(sums[1][1]),
        left_out: others,
    })
}

/// Whether the metal of the complex has a vacant site.
fn is_vacant(c: &Complex) -> bool {
    c.name == VACANT_PROBE
}

/// The stage `learn` for the ligands of `section`.
pub(super) fn learn(
    section: &JsonValue,
    base: &Path,
    common: &[String],
    registry: &CalculatorRegistry,
    dir: &Path,
    log: &Logger,
) -> MoptResult<SpeciesTable> {
    let request = Request::read(section, base)?;
    let tools = Tools {
        common,
        registry,
        log,
    };
    let mut columns = request.parameters.clone();
    columns.extend(request.sterics.columns().iter().map(|c| (*c).to_string()));
    let mut table = SpeciesTable::new(columns, Vec::new())?;
    let mut left_out = format!(
        "species,{},{},{},{},{}\n",
        SOFT[0], SOFT[1], SOFT[2], SOFT[5], SOFT[6]
    );
    log.info("model_ligand: this section is experimental; look at the fits before using them.");
    for ligand in &request.ligands {
        let own = dir.join(format!("ligand_{}", ligand.name));
        std::fs::create_dir_all(&own)?;
        let fitted = one(&tools, &request, ligand, &own)
            .context(format!("model_ligand.ligands.{}", ligand.name));
        let (row, own_left_out) = match fitted {
            Ok(found) => found,
            // A calculation that fails for one ligand does not take the others with it.
            Err(e @ (MoptError::Calculator(_) | MoptError::Convergence(_)))
                if request.ligands.len() > 1 =>
            {
                log.warn(&format!("{e}; this ligand is left out"));
                continue;
            }
            Err(e) => return Err(e),
        };
        table.set(&ligand.name, row)?;
        std::fs::write(dir.join(SPECIES_FILE), table.to_csv())?;
        for x in own_left_out {
            let _ = writeln!(
                left_out,
                "{},{},{},{},{},{}",
                ligand.name, x[0], x[1], x[2], x[3], x[4]
            );
        }
        if matches!(request.sterics, Sterics::Soft) {
            std::fs::write(dir.join(LEFT_OUT_FILE), &left_out)?;
        }
    }
    if table.species.is_empty() {
        return Err(MoptError::calc(
            "model_ligand: no ligand could be fitted (the warnings say why)",
        ));
    }
    Ok(table)
}

/// The row of the table of the ligand `l`, and its strengths without one of the complexes each.
fn one(
    tools: &Tools<'_>,
    request: &Request,
    l: &Ligand,
    dir: &Path,
) -> MoptResult<(Vec<f64>, Vec<[f64; 5]>)> {
    let config = tools.config(&l.file, None)?;
    let mut start =
        read_xyz_file(&l.file, SpinCharge::default(), None).context(l.file.display())?;
    start.spin_charge = config.state.of_file(&l.file)?;
    let donor = donor_of(&start, l.donor)?;
    let free = tools
        .optimized(&start, &dir.join("free_ligand"))?
        .ok_or_else(|| MoptError::calc("the optimization of the ligand did not converge"))?;
    let cuts = find_cuts(&free, &[donor], &l.request.bonds)?;
    let distance = l.request.distance;
    let all = complexes(tools, &free, donor, &request.probes, dir)?;
    let settings = fit_settings(
        tools, request, &l.name, &free, donor, &cuts, distance, &all, dir,
    )?;
    let file = dir.join("fit.json");
    std::fs::write(&file, settings.to_string_pretty())?;
    let mut row = biasopt::learn_from(&file, tools.registry, dir, tools.log)?
        .species
        .into_iter()
        .next()
        .map(|(_, v)| v)
        .ok_or_else(|| MoptError::calc("the fit gave no parameters"))?;
    let model = cut(&free, &cuts, distance)?;
    // The columns of the fit are in the order of the names.
    let mut names = request.parameters.clone();
    names.sort();
    let value = |p: &String| names.iter().position(|n| n == p).map_or(0.0, |k| row[k]);
    row = request.parameters.iter().map(value).collect();
    let kind = request
        .parameters
        .iter()
        .zip(&row)
        .map(|(p, v)| format!("{p}={v}"))
        .collect::<Vec<_>>()
        .join(",");
    let caps = format!("{}@{kind}", named(&model.caps));
    let mut cap = BTreeMap::from([
        ("name".to_string(), text(l.name.clone())),
        ("element".to_string(), text("H")),
        (
            "parameters".to_string(),
            JsonValue::Object(
                request
                    .parameters
                    .iter()
                    .zip(&row)
                    .map(|(p, v)| (p.clone(), JsonValue::Number(*v)))
                    .collect(),
            ),
        ),
    ]);
    let mut left_out = Vec::new();
    let bulk = match request.sterics {
        Sterics::None => None,
        Sterics::Soft => {
            let pair = if request.pair {
                let found = tools
                    .optimized(
                        &side_by_side(&free, donor)?,
                        &dir.join(format!("complex_{PAIR_PROBE}")),
                    )
                    .context("the complex with two of the ligands")?;
                if found.is_none() {
                    tools.log.warn(
                        "the complex with two of the ligands did not converge; the crowding is zero",
                    );
                }
                found
            } else {
                None
            };
            let fitted = soft(
                tools,
                request,
                &free,
                donor,
                &cuts,
                distance,
                &kind,
                &all,
                pair.as_ref(),
                dir,
            )?;
            left_out = fitted.left_out;
            Some(((fitted.constants, fitted.error), "-softbody"))
        }
        Sterics::Ovoid(shape) => Some((
            steric(
                tools, request, shape, &free, donor, &cuts, &model, &caps, dir,
            )?,
            "-aerpv2",
        )),
    };
    if let Some(((constants, error), option)) = bulk {
        let mut own: BTreeMap<String, JsonValue> = request
            .sterics
            .columns()
            .iter()
            .zip(&constants)
            .map(|(n, v)| ((*n).to_string(), JsonValue::Number(*v)))
            .collect();
        own.insert("option".to_string(), text(option));
        own.insert("rms_kcal_mol".to_string(), JsonValue::Number(error));
        cap.insert("sterics".to_string(), JsonValue::Object(own));
        row.extend(constants);
    }
    std::fs::write(
        dir.join(format!("{}_cap.json", l.name)),
        JsonValue::Object(cap).to_string_pretty(),
    )?;
    write_xyz_file(
        dir.join(format!("{}_model.xyz", l.name)),
        &model.system,
        None,
    )?;
    Ok((row, left_out))
}
