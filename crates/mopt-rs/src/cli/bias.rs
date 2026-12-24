//! Bias-potential options shared by the commands that take MultiOptPy's `parser_for_biasforce`
//! options (`-ma`, `-kp`, ..., `-nrp`).
//!
//! Parsing gives system-independent [`BiasSpec`]s (numbers in atomic units, atom ids); each is
//! built into a [`PesTerm`] for a concrete structure with [`BiasSpec::build`], because several
//! potentials take per-element parameters. Units follow MultiOptPy's help texts: distances in
//! Angstrom, angles in degrees, energies of LJ / well / metadynamics / AFIR terms in kJ/mol,
//! spring constants in atomic units, forces in pN. Terms whose constant is zero are skipped, as
//! in MultiOptPy.
//!
//! MultiOptPy: `interface.py:parser_for_biasforce`, `force_data_parser`, and
//!  `Potential/potential.py:make_bias_pot_obj_list`.
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use crate::core_infra::arg_parser::{parse_atom_indices_one_based, ParsedArgs};
use crate::domain::{AtomId, MolecularSystem, Units};
use crate::error::{MoptError, MoptResult};
use crate::pes::bias::artificial_force::{
    Calibration, ComponentSpec, Kind, Norm, Over, SpecStrength, Target, Wall,
};
use crate::pes::bias::coordinate::{CountRadius, Images, Schedule};
use crate::pes::bias::orientation::Approach;
use crate::pes::bias::{
    AdBias, Afir, AngleContinuation, AsymmetricEllipsoids, Axis, BondRange, CollectiveVariable,
    Cone, ConeRepulsive, DihedralForm, Ellipsoid, EllipsoidVariant, ExpressionBias, Flux,
    ForceSpec, KeepAngle, KeepDihedral, KeepDistance, KeepOutOfPlane, LjCenter, LjGaussian,
    LjParameters, LjRepulsive, Metadynamics, MetadynamicsCv, MicroBias, MorseDistance, NanoReactor,
    PullingForce, Ramp, SoftBodies, SoftBody, SpacerModel, Universal, VoidPoint, Well,
    WellGeometry, WellPotential,
};
use crate::pes::PesTerm;

/// The settings of the relaxation of the auxiliary variables of a bias: the defaults, with the
/// methods of the optimizer registry for the fallback to FIRE (`crate::pes::microiter`).
fn auxiliary_relaxation() -> crate::pes::microiter::MicroSettings {
    crate::opt::micro::settings()
}

const A2B: f64 = Units::ANGSTROM_TO_BOHR;
const DEG: f64 = Units::DEG_TO_RAD;
const KJ: f64 = Units::KJ_MOL_TO_HARTREE;

/// One parsed bias option.
#[derive(Debug, Clone)]
pub struct BiasSpec {
    /// Option key (MultiOptPy's argparse destination), used in term labels.
    pub key: String,
    /// The potential.
    pub kind: BiasKind,
}

/// Builds a user-registered bias for a structure (see [`BiasRegistry`]).
pub trait BiasBuilder: Send + Sync + std::fmt::Debug {
    /// Term for `sys`.
    fn build(&self, sys: &MolecularSystem) -> MoptResult<Arc<dyn PesTerm>>;
}

/// Parser of a user-registered bias option: arguments to builders.
pub type CustomBiasParser =
    Arc<dyn Fn(&[String]) -> MoptResult<Vec<Arc<dyn BiasBuilder>>> + Send + Sync>;

/// Bias options by flag: the built-in ones and those registered by users.
#[derive(Clone, Default)]
pub struct BiasRegistry {
    custom: Vec<(String, String, CustomBiasParser)>,
}

impl std::fmt::Debug for BiasRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(self.custom.iter().map(|c| &c.0))
            .finish()
    }
}

impl BiasRegistry {
    /// Registry with the built-in options only.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register option `flag` (e.g. `"-mybias"`) with term labels `key_0`, `key_1`, ...
    pub fn register(&mut self, flag: &str, key: &str, parser: CustomBiasParser) -> MoptResult<()> {
        let taken = PARSERS.iter().any(|p| p.1 == flag || p.0 == key)
            || self.custom.iter().any(|c| c.0 == flag || c.1 == key);
        if taken || !flag.starts_with('-') || key.is_empty() {
            return Err(MoptError::config(format!(
                "cannot register bias option '{flag}' ('{key}'): taken or invalid"
            )));
        }
        self.custom
            .push((flag.to_string(), key.to_string(), parser));
        Ok(())
    }

    /// Flags and keys of all options.
    pub fn options(&self) -> Vec<(String, String)> {
        PARSERS
            .iter()
            .map(|p| (p.1.to_string(), p.0.to_string()))
            .chain(self.custom.iter().map(|c| (c.0.clone(), c.1.clone())))
            .collect()
    }

    /// Biases of option `flag` (or its key) with arguments `tokens`.
    pub fn parse_option(&self, flag: &str, tokens: &[String]) -> MoptResult<Vec<BiasSpec>> {
        let bare = flag.trim_start_matches('-');
        if let Some(c) = self.custom.iter().find(|c| c.0 == flag || c.1 == bare) {
            return Ok((c.2)(tokens)?
                .into_iter()
                .map(|b| BiasSpec {
                    key: c.1.clone(),
                    kind: BiasKind::Custom(b),
                })
                .collect());
        }
        let &(key, flag, parse) = PARSERS
            .iter()
            .find(|p| p.1 == flag || p.0 == bare)
            .ok_or_else(|| MoptError::parse(format!("unknown bias option '{flag}'")))?;
        Ok(parse(flag, tokens)?
            .into_iter()
            .map(|kind| BiasSpec {
                key: key.to_string(),
                kind,
            })
            .collect())
    }
}

/// Parsed parameters of a bias option (atomic units).
#[derive(Debug, Clone)]
#[allow(missing_docs)]
pub enum BiasKind {
    Afir(Afir),
    Distance(KeepDistance),
    Morse(MorseDistance),
    Angle(KeepAngle),
    Dihedral(KeepDihedral),
    OutOfPlane(KeepOutOfPlane),
    VoidPoint(VoidPoint),
    Universal(Universal),
    Flux(Flux),
    BondRange(BondRange),
    Pulling(PullingForce),
    Well(WellPotential),
    /// `-rp`: fragments and parameters (resolved with the elements).
    Lj {
        a: Vec<AtomId>,
        b: Vec<AtomId>,
        params: LjParameters,
    },
    /// `-rpv2`.
    LjCenter {
        center: [AtomId; 2],
        length: f64,
        targets: Vec<AtomId>,
        params: LjParameters,
        constants: [f64; 2],
        orders: [f64; 2],
    },
    LjGaussian(LjGaussian),
    /// `-cp`.
    Cone {
        center: AtomId,
        three: [AtomId; 3],
        targets: Vec<AtomId>,
        well: f64,
        distance: f64,
        angle: f64,
    },
    /// `-smp`.
    Spacer {
        targets: Vec<AtomId>,
        eps: f64,
        sigma: f64,
        cavity: f64,
        particles: usize,
    },
    /// `-metad` (all variables in one bias).
    Metadynamics(Vec<MetadynamicsCv>),
    /// `-aerp` / `-aerpv2` (all ellipsoids of an option in one bias).
    Ellipsoids(Vec<Ellipsoid>, EllipsoidVariant),
    /// `-softbody` (all bodies of an option in one bias).
    SoftBodies(Vec<SoftBody>),
    /// `-nrp`; masses are taken from the structure.
    NanoReactor(NanoReactor),
    /// `-ubias`: an expression.
    Expression(ExpressionBias),
    /// `-af`, `-pull`: artificial forces on coordinates (resolved with the structure).
    ArtificialForce(ForceSpec),
    /// `-orient cone`.
    OrientCone(Cone),
    /// `-orient axis`.
    OrientAxis(Axis),
    /// A user-registered option.
    Custom(Arc<dyn BiasBuilder>),
}

fn num(opt: &str, t: &str) -> MoptResult<f64> {
    t.trim()
        .parse::<f64>()
        .map_err(|e| MoptError::parse(format!("{opt}: invalid number '{t}' ({e})")))
}

fn nums<const N: usize>(opt: &str, t: &str) -> MoptResult<[f64; N]> {
    let v = t
        .split(',')
        .map(|x| num(opt, x))
        .collect::<MoptResult<Vec<f64>>>()?;
    v.try_into().map_err(|v: Vec<f64>| {
        MoptError::parse(format!(
            "{opt}: expected {N} comma-separated values, got {}",
            v.len()
        ))
    })
}

fn atoms(t: &str) -> MoptResult<Vec<AtomId>> {
    parse_atom_indices_one_based(t)?
        .into_iter()
        .map(AtomId::from_one_based)
        .collect()
}

fn fixed<const N: usize>(opt: &str, t: &str) -> MoptResult<[AtomId; N]> {
    atoms(t)?.try_into().map_err(|v: Vec<AtomId>| {
        MoptError::parse(format!(
            "{opt}: expected {N} atoms, got {} in '{t}'",
            v.len()
        ))
    })
}

fn ramp(opt: &str, t: &str, scale: f64) -> MoptResult<Ramp> {
    let r = Ramp::parse(t).map_err(|e| MoptError::parse(format!("{opt}: {e}")))?;
    Ok(Ramp {
        start: r.start * scale,
        end: r.end.map(|e| e * scale),
    })
}

fn chunks<'a>(
    opt: &str,
    tokens: &'a [String],
    n: usize,
) -> MoptResult<std::slice::Chunks<'a, String>> {
    if tokens.len().is_multiple_of(n) {
        Ok(tokens.chunks(n))
    } else {
        Err(MoptError::parse(format!(
            "{opt} expects groups of {n} arguments, got {}",
            tokens.len()
        )))
    }
}

fn lj_params(opt: &str, mode: &str, well: f64, dist: f64) -> MoptResult<LjParameters> {
    match mode.to_ascii_lowercase().as_str() {
        "scale" => Ok(LjParameters::Scale {
            well,
            distance: dist,
        }),
        "value" => Ok(LjParameters::Value {
            well: well * KJ,
            distance: dist * A2B,
        }),
        other => Err(MoptError::parse(format!(
            "{opt}: last argument must be 'scale' or 'value', got '{other}'"
        ))),
    }
}

fn well(opt: &str, energy: &str, limits: &str) -> MoptResult<Well> {
    let l = nums::<4>(opt, limits)?;
    let w = Well {
        wall: num(opt, energy)? * KJ,
        limits: l.map(|x| x * A2B),
    };
    if w.is_valid() {
        Ok(w)
    } else {
        Err(MoptError::parse(format!(
            "{opt}: limits must satisfy a < b < c < d, got '{limits}'"
        )))
    }
}

/// Options in the order they are applied, with their parsers.
type Parser = fn(&'static str, &[String]) -> MoptResult<Vec<BiasKind>>;

const PARSERS: &[(&str, &str, Parser)] = &[
    ("manual_AFIR", "-ma", parse_afir),
    ("repulsive_potential", "-rp", parse_rp),
    ("repulsive_potential_v2", "-rpv2", parse_rpv2),
    ("repulsive_potential_gaussian", "-rpg", parse_rpg),
    ("cone_potential", "-cp", parse_cp),
    ("flux_potential", "-fp", parse_fp),
    ("keep_pot", "-kp", parse_kp),
    ("keep_pot_v2", "-kpv2", parse_kpv2),
    ("anharmonic_keep_pot", "-akp", parse_akp),
    ("keep_angle", "-ka", parse_ka),
    ("keep_angle_v2", "-kav2", parse_kav2),
    ("universal_potential", "-up", parse_up),
    ("keep_dihedral_angle", "-kda", parse_kda),
    ("keep_out_of_plain_angle", "-kopa", parse_kopa),
    ("keep_dihedral_angle_v2", "-kdav2", parse_kdav2),
    ("keep_dihedral_angle_cos", "-kdac", parse_kdac),
    ("keep_out_of_plain_angle_v2", "-kopav2", parse_kopav2),
    ("void_point_pot", "-vpp", parse_vpp),
    ("bond_range_potential", "-brp", parse_brp),
    ("well_pot", "-wp", parse_wp),
    ("wall_well_pot", "-wwp", parse_wwp),
    ("void_point_well_pot", "-vpwp", parse_vpwp),
    ("around_well_pot", "-awp", parse_awp),
    ("spacer_model_potential", "-smp", parse_smp),
    ("metadynamics", "-metad", parse_metad),
    ("linear_mechano_force_pot", "-lmefp", parse_lmefp),
    ("linear_mechano_force_pot_v2", "-lmefpv2", parse_lmefpv2),
    (
        "asymmetric_ellipsoidal_repulsive_potential",
        "-aerp",
        parse_aerp,
    ),
    (
        "asymmetric_ellipsoidal_repulsive_potential_v2",
        "-aerpv2",
        parse_aerpv2,
    ),
    ("soft_body", "-softbody", parse_soft_body),
    ("nano_reactor_potential", "-nrp", parse_nrp),
    ("user_bias_expression", "-ubias", parse_ubias),
    ("artificial_force", "-af", parse_af),
    ("orientation_bias", "-orient", parse_orient),
    ("pulling_force", "-pull", parse_pull),
];

/// The options that are experimental (an extension of mopt-rs that is tested but not
/// validated on reactions), by key.
const EXPERIMENTAL: &[&str] = &["artificial_force", "orientation_bias"];

/// Leave the warning of the experimental options for the log, once in a process.
fn warn_experimental(flag: &str) {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        crate::core_infra::log::notice(
            crate::core_infra::log::Level::Warn,
            &format!(
                "{flag}: the artificial forces on coordinates (-af) and the orientation terms \
             (-orient) are experimental. They are an extension of mopt-rs, not a published \
             method: their derivatives and their behaviour on model barriers are tested, but \
             they are not validated on reactions. Check the paths they give."
            ),
        );
    }
}

/// Leave one line on the term `term` of the option `key` for the log of the run: every
/// coordinate with its value in `sys`, its span, and the `alpha` its strength comes to.
/// Each set of coordinates is described once in a process (the terms of a run are built
/// again for every job and every structure).
fn describe_once(key: &str, term: &crate::pes::bias::ArtificialForce, sys: &MolecularSystem) {
    static DESCRIBED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let signature = format!("{key}: {}", term.signature());
    let Ok(mut described) = DESCRIBED.lock() else {
        return;
    };
    if !described.contains(&signature) {
        described.push(signature);
        crate::core_infra::log::notice(
            crate::core_infra::log::Level::Info,
            &format!("{key}: {}", term.describe(sys)),
        );
    }
}

/// The atoms (0-based) bonded to the root of a soft body that it acts on, apart from metals: the
/// bridge of a chelating ligand, say, which the parameters of a substituent do not include. One
/// entry for each root that has any.
fn unnamed_neighbours(sys: &MolecularSystem, list: &[SoftBody]) -> Vec<(usize, Vec<usize>)> {
    let graph = crate::workflow::scan::rigid::bond_graph(sys);
    let mut out: Vec<(usize, Vec<usize>)> = Vec::new();
    for body in list.iter().filter(|b| b.root.index() < sys.n_atoms()) {
        let root = body.root.index();
        if out.iter().any(|(r, _)| *r == root) {
            continue;
        }
        let found: Vec<usize> = (0..sys.n_atoms())
            .filter(|&a| {
                a != root
                    && a != body.axis_atom.index()
                    && !body.off_targets.iter().any(|t| t.index() == a)
                    && graph.adjacency[root].iter().any(|n| n.index() == a)
                    && !crate::analysis::geometric_descriptors::is_metal(
                        sys.elements[a].atomic_number(),
                    )
            })
            .collect();
        if !found.is_empty() {
            out.push((root, found));
        }
    }
    out
}

/// Warn, once for each set of atoms, of [`unnamed_neighbours`].
fn warn_of_bridges(sys: &MolecularSystem, list: &[SoftBody]) {
    static SAID: std::sync::Mutex<Vec<(usize, Vec<usize>)>> = std::sync::Mutex::new(Vec::new());
    for entry in unnamed_neighbours(sys, list) {
        let Ok(mut said) = SAID.lock() else {
            break;
        };
        if said.contains(&entry) {
            continue;
        }
        let atoms: Vec<String> = entry.1.iter().map(|a| (a + 1).to_string()).collect();
        crate::core_infra::log::notice(
            crate::core_infra::log::Level::Warn,
            &format!(
                "-softbody: the bodies of atom {} act on its neighbour(s) {}. If these belong to the \
                 same ligand (the bridge between two donors), name all atoms of the bridge: own=ATOMS \
                 behind the atoms of -mlig, or the ninth value of -softbody",
                entry.0 + 1,
                atoms.join(",")
            ),
        );
        said.push(entry);
    }
}

/// Option keys handled here.
pub fn bias_keys() -> impl Iterator<Item = &'static str> {
    PARSERS.iter().map(|p| p.0)
}

/// All built-in bias options of `p`.
pub fn parse_biases(p: &ParsedArgs) -> MoptResult<Vec<BiasSpec>> {
    let mut out = Vec::new();
    let bodies = super::model_ligand::soft_bodies(p)?;
    for &(key, flag, parse) in PARSERS {
        let tokens = if key == "soft_body" {
            bodies.as_slice()
        } else {
            p.get_list(key)
        };
        if tokens.is_empty() {
            continue;
        }
        if EXPERIMENTAL.contains(&key) {
            warn_experimental(flag);
        }
        for kind in parse(flag, tokens)? {
            out.push(BiasSpec {
                key: key.to_string(),
                kind,
            });
        }
    }
    Ok(out)
}

/// The built-in bias options of `p` as written: flag and arguments, in the order they are
/// applied (the bodies of `-mlig` as the `-softbody` they stand for).
pub fn present_bias_options(p: &ParsedArgs) -> MoptResult<Vec<(String, Vec<String>)>> {
    let bodies = super::model_ligand::soft_bodies(p)?;
    Ok(PARSERS
        .iter()
        .filter_map(|&(key, flag, _)| {
            let tokens = if key == "soft_body" {
                bodies.as_slice()
            } else {
                p.get_list(key)
            };
            (!tokens.is_empty()).then(|| (flag.to_string(), tokens.to_vec()))
        })
        .collect())
}

/// Built-in bias option given by flag (`"-kp"`) or key and its tokens, e.g. from Python.
pub fn parse_bias_option(flag: &str, tokens: &[String]) -> MoptResult<Vec<BiasSpec>> {
    BiasRegistry::new().parse_option(flag, tokens)
}

impl BiasSpec {
    /// Term for `sys`.
    pub fn build(&self, sys: &MolecularSystem) -> MoptResult<Arc<dyn PesTerm>> {
        let el = &sys.elements;
        Ok(match &self.kind {
            BiasKind::Afir(t) => Arc::new(t.clone()),
            BiasKind::Distance(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::Morse(b) => {
                b.validate()?;
                Arc::new(AdBias::new(b.clone()))
            }
            BiasKind::Angle(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::Dihedral(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::OutOfPlane(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::VoidPoint(b) => {
                b.validate()?;
                Arc::new(AdBias::new(b.clone()))
            }
            BiasKind::Universal(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::Flux(b) => {
                b.validate()?;
                Arc::new(AdBias::new(b.clone()))
            }
            BiasKind::BondRange(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::Pulling(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::Well(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::Lj { a, b, params } => {
                Arc::new(AdBias::new(LjRepulsive::new(el, a, b, *params)))
            }
            BiasKind::LjCenter {
                center,
                length,
                targets,
                params,
                constants,
                orders,
            } => Arc::new(AdBias::new(LjCenter::new(
                el, *center, *length, targets, *params, *constants, *orders,
            ))),
            BiasKind::LjGaussian(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::Cone {
                center,
                three,
                targets,
                well,
                distance,
                angle,
            } => Arc::new(AdBias::new(ConeRepulsive::new(
                el, *center, *three, targets, *well, *distance, *angle,
            ))),
            BiasKind::Spacer {
                targets,
                eps,
                sigma,
                cavity,
                particles,
            } => Arc::new(MicroBias::with_settings(
                SpacerModel::new(el, targets, *eps, *sigma, *cavity, *particles),
                auxiliary_relaxation(),
            )),
            BiasKind::Metadynamics(cvs) => Arc::new(AdBias::new(Metadynamics::new(cvs.clone()))),
            BiasKind::Ellipsoids(list, variant) => Arc::new(MicroBias::with_settings(
                AsymmetricEllipsoids::new(el, list.clone(), *variant),
                auxiliary_relaxation(),
            )),
            BiasKind::SoftBodies(list) => {
                warn_of_bridges(sys, list);
                Arc::new(AdBias::new(SoftBodies::new(el, list.clone())))
            }
            BiasKind::NanoReactor(n) => {
                let mut n = n.clone();
                n.atoms = sys
                    .atoms()
                    .map(|a| (a, sys.element(a).mass_amu()))
                    .collect();
                Arc::new(AdBias::new(n))
            }
            // With cell functions (`volume()`, `cell_a()`, ...) the term that sees the lattice
            // and gives the stress (`pes::bias::CellExpression`); otherwise the term of atoms.
            BiasKind::Expression(e) => e.clone().into_term(),
            BiasKind::ArtificialForce(spec) => {
                let term = spec.build(sys)?.with_notices();
                describe_once(&self.key, &term, sys);
                Arc::new(term)
            }
            BiasKind::OrientCone(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::OrientAxis(b) => Arc::new(AdBias::new(b.clone())),
            BiasKind::Custom(b) => b.build(sys)?,
        })
    }

    /// Label of the `k`-th term of this option.
    pub fn label(&self, k: usize) -> String {
        match self.key.as_str() {
            // MultiOptPy's name for AFIR terms.
            "manual_AFIR" => format!("AFIR_pot_{k}"),
            key => format!("{key}_{k}"),
        }
    }
}

fn parse_afir(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 3)? {
        let g = Ramp::parse(&c[0]).map_err(|e| MoptError::parse(format!("{opt}: {e}")))?;
        if g.has_zero() {
            continue;
        }
        let term = Afir::new(g.start, atoms(&c[1])?, atoms(&c[2])?)?;
        out.push(BiasKind::Afir(match g.end {
            Some(e) => term.ramp_to(e),
            None => term,
        }));
    }
    Ok(out)
}

fn parse_rp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 5)? {
        let (w, d) = (num(opt, &c[0])?, num(opt, &c[1])?);
        if w == 0.0 {
            continue;
        }
        out.push(BiasKind::Lj {
            a: atoms(&c[2])?,
            b: atoms(&c[3])?,
            params: lj_params(opt, &c[4], w, d)?,
        });
    }
    Ok(out)
}

fn parse_rpv2(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 10)? {
        let (w, d) = (num(opt, &c[0])?, num(opt, &c[1])?);
        if w == 0.0 {
            continue;
        }
        out.push(BiasKind::LjCenter {
            length: num(opt, &c[2])? * A2B,
            constants: [num(opt, &c[3])?, num(opt, &c[4])?],
            orders: [num(opt, &c[5])?, num(opt, &c[6])?],
            center: fixed(opt, &c[7])?,
            targets: atoms(&c[8])?,
            params: lj_params(opt, &c[9], w, d)?,
        });
    }
    Ok(out)
}

fn parse_rpg(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 7)? {
        let (a, b) = (atoms(&c[5])?, atoms(&c[6])?);
        let pairs = a
            .iter()
            .flat_map(|&i| b.iter().filter(move |&&j| j != i).map(move |&j| (i, j)))
            .collect();
        out.push(BiasKind::LjGaussian(LjGaussian {
            pairs,
            lj_well: num(opt, &c[0])? * KJ,
            lj_distance: num(opt, &c[1])? * A2B,
            gauss_well: num(opt, &c[2])? * KJ,
            gauss_distance: num(opt, &c[3])? * A2B,
            gauss_range: num(opt, &c[4])? * A2B,
        }));
    }
    Ok(out)
}

fn parse_cp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 6)? {
        let well = num(opt, &c[0])?;
        if well == 0.0 {
            continue;
        }
        out.push(BiasKind::Cone {
            well: well * KJ,
            distance: num(opt, &c[1])? * A2B,
            angle: num(opt, &c[2])? * DEG,
            center: fixed::<1>(opt, &c[3])?[0],
            three: fixed(opt, &c[4])?,
            targets: atoms(&c[5])?,
        });
    }
    Ok(out)
}

fn parse_fp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 4)? {
        let k = nums::<3>(opt, &c[0])?;
        if k.iter().all(|&x| x == 0.0) {
            continue;
        }
        let flux = Flux {
            k,
            order: nums(opt, &c[1])?,
            point: nums::<3>(opt, &c[2])?.map(|x| x * A2B),
            atoms: atoms(&c[3])?,
        };
        flux.validate()?;
        out.push(BiasKind::Flux(flux));
    }
    Ok(out)
}

fn distance(
    opt: &str,
    k: &str,
    r0: &str,
    a: Vec<AtomId>,
    b: Vec<AtomId>,
) -> MoptResult<Option<BiasKind>> {
    let k = ramp(opt, k, 1.0)?;
    if k.has_zero() && k.end.is_none() {
        return Ok(None);
    }
    Ok(Some(BiasKind::Distance(KeepDistance {
        a,
        b,
        k,
        r0: ramp(opt, r0, A2B)?,
    })))
}

fn parse_kp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 3)? {
        let [a, b] = fixed(opt, &c[2])?;
        out.extend(distance(opt, &c[0], &c[1], vec![a], vec![b])?);
    }
    Ok(out)
}

fn parse_kpv2(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 4)? {
        out.extend(distance(opt, &c[0], &c[1], atoms(&c[2])?, atoms(&c[3])?)?);
    }
    Ok(out)
}

fn parse_akp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 4)? {
        let depth = num(opt, &c[0])?;
        if depth == 0.0 {
            continue;
        }
        let morse = MorseDistance {
            depth,
            k: num(opt, &c[1])?,
            r0: num(opt, &c[2])? * A2B,
            pair: fixed(opt, &c[3])?,
        };
        morse.validate()?;
        out.push(BiasKind::Morse(morse));
    }
    Ok(out)
}

fn angle(
    opt: &str,
    k: &str,
    theta: &str,
    groups: [Vec<AtomId>; 3],
    c: AngleContinuation,
) -> MoptResult<Option<BiasKind>> {
    let k = ramp(opt, k, 1.0)?;
    if k.has_zero() && k.end.is_none() {
        return Ok(None);
    }
    Ok(Some(BiasKind::Angle(KeepAngle {
        groups,
        k,
        theta0: ramp(opt, theta, DEG)?,
        continuation: c,
    })))
}

fn parse_ka(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 3)? {
        let [a, b, d] = fixed(opt, &c[2])?;
        let g = [vec![a], vec![b], vec![d]];
        out.extend(angle(opt, &c[0], &c[1], g, AngleContinuation::Series)?);
    }
    Ok(out)
}

fn parse_kav2(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 5)? {
        let g = [atoms(&c[2])?, atoms(&c[3])?, atoms(&c[4])?];
        out.extend(angle(opt, &c[0], &c[1], g, AngleContinuation::Quadratic)?);
    }
    Ok(out)
}

fn parse_up(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 2)? {
        let v = num(opt, &c[0])?;
        if v == 0.0 {
            continue;
        }
        out.push(BiasKind::Universal(Universal {
            c: v * KJ,
            atoms: atoms(&c[1])?,
        }));
    }
    Ok(out)
}

fn dihedral(
    opt: &str,
    k: &str,
    phi: &str,
    groups: [Vec<AtomId>; 4],
    form: DihedralForm,
) -> MoptResult<Option<BiasKind>> {
    let k = ramp(opt, k, 1.0)?;
    if k.has_zero() && k.end.is_none() {
        return Ok(None);
    }
    Ok(Some(BiasKind::Dihedral(KeepDihedral {
        groups,
        k,
        phi0: ramp(opt, phi, DEG)?,
        form,
    })))
}

fn single4(opt: &str, t: &str) -> MoptResult<[Vec<AtomId>; 4]> {
    Ok(fixed::<4>(opt, t)?.map(|a| vec![a]))
}

fn parse_kda(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 3)? {
        out.extend(dihedral(
            opt,
            &c[0],
            &c[1],
            single4(opt, &c[2])?,
            DihedralForm::Harmonic,
        )?);
    }
    Ok(out)
}

fn groups4(c: &[String]) -> MoptResult<[Vec<AtomId>; 4]> {
    Ok([atoms(&c[0])?, atoms(&c[1])?, atoms(&c[2])?, atoms(&c[3])?])
}

fn parse_kdav2(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 6)? {
        out.extend(dihedral(
            opt,
            &c[0],
            &c[1],
            groups4(&c[2..])?,
            DihedralForm::Harmonic,
        )?);
    }
    Ok(out)
}

fn parse_kdac(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 7)? {
        let form = DihedralForm::Cosine {
            n: num(opt, &c[1])?,
        };
        out.extend(dihedral(opt, &c[0], &c[2], groups4(&c[3..])?, form)?);
    }
    Ok(out)
}

fn oop(opt: &str, k: &str, chi: &str, groups: [Vec<AtomId>; 4]) -> MoptResult<Option<BiasKind>> {
    let k = ramp(opt, k, 1.0)?;
    if k.has_zero() && k.end.is_none() {
        return Ok(None);
    }
    Ok(Some(BiasKind::OutOfPlane(KeepOutOfPlane {
        groups,
        k,
        chi0: ramp(opt, chi, DEG)?,
    })))
}

fn parse_kopa(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 3)? {
        out.extend(oop(opt, &c[0], &c[1], single4(opt, &c[2])?)?);
    }
    Ok(out)
}

fn parse_kopav2(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 6)? {
        out.extend(oop(opt, &c[0], &c[1], groups4(&c[2..])?)?);
    }
    Ok(out)
}

fn parse_vpp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 5)? {
        let k = num(opt, &c[0])?;
        if k == 0.0 {
            continue;
        }
        let (r0, point, order) = (
            num(opt, &c[1])? * A2B,
            nums::<3>(opt, &c[2])?.map(|x| x * A2B),
            num(opt, &c[4])?,
        );
        for atom in atoms(&c[3])? {
            let term = VoidPoint {
                atom,
                point,
                k,
                r0,
                order,
            };
            term.validate()?;
            out.push(BiasKind::VoidPoint(term));
        }
    }
    Ok(out)
}

fn parse_brp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 6)? {
        out.push(BiasKind::BondRange(BondRange {
            upper_const: num(opt, &c[0])?,
            lower_const: num(opt, &c[1])?,
            upper: num(opt, &c[2])? * A2B,
            lower: num(opt, &c[3])? * A2B,
            a: atoms(&c[4])?,
            b: atoms(&c[5])?,
        }));
    }
    Ok(out)
}

fn well_kind(well: Well, geometry: WellGeometry) -> BiasKind {
    BiasKind::Well(WellPotential { well, geometry })
}

fn parse_wp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    chunks(opt, t, 4)?
        .map(|c| {
            let g = WellGeometry::Fragments {
                a: atoms(&c[1])?,
                b: atoms(&c[2])?,
            };
            Ok(well_kind(well(opt, &c[0], &c[3])?, g))
        })
        .collect()
}

fn parse_wwp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    chunks(opt, t, 4)?
        .map(|c| {
            let axis = match c[1].trim().to_ascii_lowercase().as_str() {
                "x" => 0,
                "y" => 1,
                "z" => 2,
                other => {
                    return Err(MoptError::parse(format!(
                        "{opt}: direction must be x, y, or z, got '{other}'"
                    )))
                }
            };
            let g = WellGeometry::Wall {
                axis,
                targets: atoms(&c[3])?,
            };
            Ok(well_kind(well(opt, &c[0], &c[2])?, g))
        })
        .collect()
}

fn parse_vpwp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    chunks(opt, t, 4)?
        .map(|c| {
            let g = WellGeometry::Point {
                point: nums::<3>(opt, &c[1])?.map(|x| x * A2B),
                targets: atoms(&c[3])?,
            };
            Ok(well_kind(well(opt, &c[0], &c[2])?, g))
        })
        .collect()
}

fn parse_awp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    chunks(opt, t, 4)?
        .map(|c| {
            let g = WellGeometry::Around {
                center: atoms(&c[1])?,
                targets: atoms(&c[3])?,
            };
            Ok(well_kind(well(opt, &c[0], &c[2])?, g))
        })
        .collect()
}

fn parse_smp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    chunks(opt, t, 5)?
        .map(|c| {
            let n = c[3]
                .trim()
                .parse::<usize>()
                .map_err(|e| MoptError::parse(format!("{opt}: particle number '{}': {e}", c[3])))?;
            Ok(BiasKind::Spacer {
                eps: num(opt, &c[0])? * KJ,
                sigma: num(opt, &c[1])? * A2B,
                cavity: num(opt, &c[2])?,
                particles: n,
                targets: atoms(&c[4])?,
            })
        })
        .collect()
}

fn parse_metad(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut cvs = Vec::new();
    for c in chunks(opt, t, 4)? {
        let height = num(opt, &c[1])? * KJ;
        let w = num(opt, &c[2])?;
        let (cv, width) = match c[0].trim().to_ascii_lowercase().as_str() {
            "bond" => (CollectiveVariable::Bond(fixed(opt, &c[3])?), w * A2B),
            "angle" => (CollectiveVariable::Angle(fixed(opt, &c[3])?), w * DEG),
            "dihedral" => (CollectiveVariable::Dihedral(fixed(opt, &c[3])?), w * DEG),
            "outofplain" | "outofplane" => {
                (CollectiveVariable::OutOfPlane(fixed(opt, &c[3])?), w * DEG)
            }
            other => {
                return Err(MoptError::parse(format!(
                    "{opt}: variable must be bond, angle, dihedral, or outofplain, got '{other}'"
                )))
            }
        };
        cvs.push(MetadynamicsCv { cv, height, width });
    }
    Ok(vec![BiasKind::Metadynamics(cvs)])
}

fn parse_lmefp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 3)? {
        let f = num(opt, &c[0])?;
        if f == 0.0 {
            continue;
        }
        out.push(BiasKind::Pulling(PullingForce {
            pairs: vec![fixed(opt, &c[1])?, fixed(opt, &c[2])?],
            force: f * Units::PN_TO_AU_FORCE,
        }));
    }
    Ok(out)
}

fn parse_lmefpv2(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut out = Vec::new();
    for c in chunks(opt, t, 2)? {
        let f = num(opt, &c[0])?;
        if f == 0.0 {
            continue;
        }
        out.push(BiasKind::Pulling(PullingForce {
            pairs: vec![fixed(opt, &c[1])?],
            force: f * Units::PN_TO_AU_FORCE,
        }));
    }
    Ok(out)
}

/// The ellipsoids of `-aerp` (`t`: its values), checked as `optmain` checks them; atoms beyond
/// `n_atoms` are an error (0: any).
pub(crate) fn ellipsoids_of_option(
    opt: &str,
    t: &[String],
    n_atoms: usize,
) -> MoptResult<Vec<Ellipsoid>> {
    let mut out = Vec::new();
    for kind in parse_ellipsoids(opt, t, EllipsoidVariant::Gnb)? {
        if let BiasKind::Ellipsoids(list, _) = kind {
            out.extend(list);
        }
    }
    for e in &out {
        let named = [e.root, e.axis_atom];
        let beyond = named
            .iter()
            .chain(&e.off_targets)
            .find(|a| n_atoms > 0 && a.index() >= n_atoms);
        if let Some(a) = beyond {
            return Err(MoptError::parse(format!(
                "{opt}: atom {} of a structure of {n_atoms} atoms",
                a.index() + 1
            )));
        }
        if e.root == e.axis_atom {
            return Err(MoptError::parse(format!(
                "{opt}: the root and the axis atom are the same"
            )));
        }
        if e.sigma.iter().any(|s| *s <= 0.0) {
            return Err(MoptError::parse(format!(
                "{opt}: the six semi-axes must be positive"
            )));
        }
    }
    Ok(out)
}

fn parse_ellipsoids(
    opt: &str,
    t: &[String],
    variant: EllipsoidVariant,
) -> MoptResult<Vec<BiasKind>> {
    let list = chunks(opt, t, 5)?
        .map(|c| {
            let [root, axis_atom] = fixed(opt, &c[3])?;
            Ok(Ellipsoid {
                root,
                axis_atom,
                eps: num(opt, &c[0])? * KJ,
                sigma: nums::<6>(opt, &c[1])?.map(|x| x * A2B),
                distance: num(opt, &c[2])? * A2B,
                off_targets: if c[4].trim().is_empty() || c[4].trim() == "0" {
                    Vec::new()
                } else {
                    atoms(&c[4])?
                },
            })
        })
        .collect::<MoptResult<Vec<_>>>()?;
    Ok(vec![BiasKind::Ellipsoids(list, variant)])
}

fn parse_aerp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    parse_ellipsoids(opt, t, EllipsoidVariant::Gnb)
}

fn parse_aerpv2(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    parse_ellipsoids(opt, t, EllipsoidVariant::Uff)
}

/// `-softbody ATTRACTION REPULSION AGOSTIC CROWDING DISTANCE RATIO ROOT,AXIS OFF METALS [...]`: the
/// bulk of a substituent ([`SoftBody`]); carbon atoms, kJ/mol, kJ/mol, (kJ/mol)^(1/2), Angstrom, the
/// ratio of the axes, and atoms (0: none).
fn parse_soft_body(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let listed = |s: &String| match s.trim() {
        "" | "0" => Ok(Vec::new()),
        _ => atoms(s),
    };
    let list = chunks(opt, t, 10)?
        .map(|c| {
            let [root, axis_atom] = fixed(opt, &c[7])?;
            let body = SoftBody {
                root,
                axis_atom,
                attraction: num(opt, &c[0])?,
                repulsion: num(opt, &c[1])? * KJ,
                agostic: num(opt, &c[2])? * KJ,
                crowding: num(opt, &c[3])? * KJ.sqrt(),
                distance: num(opt, &c[4])? * A2B,
                ratio: num(opt, &c[5])?,
                flat: num(opt, &c[6])?,
                face: None,
                off_targets: listed(&c[8])?,
                metals: listed(&c[9])?,
            };
            if root == axis_atom {
                return Err(MoptError::parse(format!(
                    "{opt}: the root and the axis atom are the same"
                )));
            }
            if [body.attraction, body.repulsion, body.agostic, body.crowding]
                .iter()
                .any(|v| *v < 0.0)
            {
                return Err(MoptError::parse(format!(
                    "{opt}: the four strengths of a body are not negative"
                )));
            }
            if [body.ratio, body.flat].iter().any(|v| v.is_nan() || *v <= 0.0) {
                return Err(MoptError::parse(format!(
                    "{opt}: the ratios of the axes of a body are positive numbers (1 and 1: a sphere)"
                )));
            }
            Ok(body)
        })
        .collect::<MoptResult<Vec<_>>>()?;
    Ok(vec![BiasKind::SoftBodies(list)])
}

/// The soft bodies of `-softbody` (`t`: its values), checked as `optmain` checks them; atoms beyond
/// `n_atoms` are an error.
pub(crate) fn check_soft_bodies(opt: &'static str, t: &[String], n_atoms: usize) -> MoptResult<()> {
    for kind in parse_soft_body(opt, t)? {
        let BiasKind::SoftBodies(list) = kind else {
            continue;
        };
        for b in &list {
            let named = [b.root, b.axis_atom];
            let mut all = named.iter().chain(&b.off_targets).chain(&b.metals);
            if let Some(a) = all.find(|a| a.index() >= n_atoms) {
                return Err(MoptError::parse(format!(
                    "{opt}: atom {} of a structure of {n_atoms} atoms",
                    a.index() + 1
                )));
            }
        }
    }
    Ok(())
}

/// `name=value` after an expression of `-ubias`: a named parameter of that expression.
fn ubias_parameter(token: &str) -> Option<(String, f64)> {
    let prefix = super::bias_constants::named_prefix(token);
    if prefix == 0 {
        return None;
    }
    let value = token[prefix..].trim().parse::<f64>().ok()?;
    Some((token[..prefix - 1].trim().to_string(), value))
}

/// `-ubias EXPRESSION [name=value ...] [EXPRESSION ...]`: every expression is a bias, and
/// the `name=value` arguments after it are its named parameters (constants the expression
/// reads by name, with exact derivatives of the energy in them).
fn parse_ubias(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut groups: Vec<(&String, Vec<(String, f64)>)> = Vec::new();
    for token in t {
        match (ubias_parameter(token), groups.last_mut()) {
            (Some(parameter), Some(group)) => group.1.push(parameter),
            (Some(_), None) => {
                return Err(MoptError::parse(format!(
                    "{opt}: the parameter '{token}' comes before any expression"
                )))
            }
            (None, _) => groups.push((token, Vec::new())),
        }
    }
    groups
        .iter()
        .map(|(e, parameters)| ExpressionBias::parse_with(e, parameters).map(BiasKind::Expression))
        .collect()
}

fn parse_nrp(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let [inner, outer, t1, t2, k1, k2] = t
        .iter()
        .map(|x| num(opt, x))
        .collect::<MoptResult<Vec<f64>>>()?
        .try_into()
        .map_err(|_| {
            MoptError::parse(format!(
                "{opt} expects 6 values: inner wall, outer wall (Angstrom), contraction and \
                 expansion times (ps), contraction and expansion force constants \
                 (kcal/mol/Angstrom^2)"
            ))
        })?;
    let ps = 1e-12 / Units::AU_TIME_TO_SEC;
    let k = Units::KCAL_MOL_TO_HARTREE / (A2B * A2B);
    Ok(vec![BiasKind::NanoReactor(NanoReactor {
        atoms: Vec::new(),
        center: crate::pes::bias::nanoreactor::MULTIOPTPY_CENTER,
        r1: outer * A2B,
        k1: k1 * k,
        r2: inner * A2B,
        k2: k2 * k,
        tau: t1 * ps,
        period: (t1 + t2) * ps,
    })])
}

/// `name=value` of `token`, when it is that.
fn key_value(token: &str) -> Option<(&str, &str)> {
    let prefix = super::bias_constants::named_prefix(token);
    (prefix > 0).then(|| (token[..prefix - 1].trim(), token[prefix..].trim()))
}

/// The words of one component of `-af`: its kind, its groups, and its `key=value` arguments.
struct ComponentWords<'a> {
    kind: Kind,
    groups: Vec<&'a str>,
    keys: Vec<(&'a str, &'a str)>,
}

/// The keys of `-af` that belong to a bias, not to one of its components.
const BIAS_KEYS: [&str; 3] = ["norm", "sched", "over"];

/// The value of the bias-level key `key` among `components` (given once at most).
fn bias_key<'a>(
    opt: &str,
    components: &[ComponentWords<'a>],
    key: &str,
) -> MoptResult<Option<&'a str>> {
    let mut found = components
        .iter()
        .flat_map(|c| &c.keys)
        .filter(|(k, _)| *k == key)
        .map(|(_, v)| *v);
    let first = found.next();
    if found.next().is_some() {
        return Err(MoptError::parse(format!(
            "{opt}: {key}= is given twice in one bias"
        )));
    }
    Ok(first)
}

/// `sched=` and `over=` of a bias: the knots, with the positions of a schedule over the
/// coordinate in the unit `unit` of the coordinate.
fn schedule_of(
    opt: &str,
    sched: Option<&str>,
    over: Option<&str>,
    unit: f64,
) -> MoptResult<Option<(Schedule, Over)>> {
    let over = match over {
        None | Some("it") => Over::Iteration,
        Some("s") => Over::Coordinate,
        Some(other) => {
            return Err(MoptError::parse(format!(
                "{opt}: over= is it (the iterations) or s (the coordinate), not '{other}'"
            )))
        }
    };
    let Some(text) = sched else {
        if over == Over::Coordinate {
            return Err(MoptError::parse(format!("{opt}: over=s needs sched=")));
        }
        return Ok(None);
    };
    let schedule = Schedule::parse(text).map_err(|e| MoptError::parse(format!("{opt}: {e}")))?;
    let schedule = match over {
        Over::Iteration => schedule,
        Over::Coordinate => Schedule::new(
            schedule
                .knots()
                .iter()
                .map(|(x, f)| (x * unit, *f))
                .collect(),
        )?,
    };
    Ok(Some((schedule, over)))
}

/// One component of `-af` from its words.
fn af_component(opt: &str, words: &ComponentWords<'_>) -> MoptResult<ComponentSpec> {
    let kind = words.kind;
    let word = kind.word();
    let unit = kind.unit();
    let groups = words
        .groups
        .iter()
        .map(|g| atoms(g))
        .collect::<MoptResult<Vec<_>>>()?;
    let mut c = ComponentSpec::new(kind, groups);
    let (mut gamma, mut alpha, mut calibration) = (None, None, None::<Calibration>);
    let (mut lower, mut upper, mut k, mut soft) = (None, None, None, None);
    let wrong_kind =
        |key: &str, kinds: &str| MoptError::parse(format!("{opt} {word}: {key}= is for {kinds}"));
    for &(key, value) in &words.keys {
        let name = format!("{opt} {word} {key}");
        let mut one_calibration = |value: Calibration| -> MoptResult<()> {
            if calibration.replace(value).is_some() {
                return Err(MoptError::parse(format!(
                    "{opt} {word}: {key}= with another of span=, n=, calib= (give one)"
                )));
            }
            Ok(())
        };
        match key {
            _ if BIAS_KEYS.contains(&key) => {}
            "gamma" => gamma = Some(num(&name, value)?),
            "alpha" => alpha = Some(num(&name, value)?),
            "span" => one_calibration(Calibration::Span(num(&name, value)? * unit))?,
            "n" => {
                if kind != Kind::Dihedral {
                    return Err(wrong_kind(
                        key,
                        "dihedral (the multiplicity of the torsion)",
                    ));
                }
                one_calibration(Calibration::Multiplicity(num(&name, value)?))?;
            }
            "calib" => match value {
                "uff" => one_calibration(Calibration::Uff)?,
                "ar" if matches!(kind, Kind::WeightedMean | Kind::Centroid | Kind::Pair) => {
                    one_calibration(Calibration::Argon)?;
                }
                other => {
                    return Err(MoptError::parse(format!(
                        "{name}: ar (the argon pair of AFIR, for distances) or uff (per atom \
                         pair, for wmean and pair), not '{other}'"
                    )))
                }
            },
            "target" => {
                c.target = Some(if value.contains(':') {
                    let knots = Schedule::parse(value)
                        .map_err(|e| MoptError::parse(format!("{name}: {e}")))?;
                    Target::Moving(Schedule::new(
                        knots.knots().iter().map(|(x, v)| (*x, v * unit)).collect(),
                    )?)
                } else {
                    Target::Fixed(num(&name, value)? * unit)
                });
            }
            "width" => c.width = Some(num(&name, value)? * unit),
            "min" => lower = Some(num(&name, value)? * unit),
            "max" => upper = Some(num(&name, value)? * unit),
            "k" => k = Some(num(&name, value)?),
            "soft" => soft = Some(num(&name, value)? * unit),
            "weight" => c.weight = num(&name, value)?,
            "p" => {
                if kind != Kind::WeightedMean {
                    return Err(wrong_kind(key, "wmean"));
                }
                c.p = num(&name, value)?;
            }
            "cut" => c.cut = Some(nums::<2>(&name, value)?.map(|x| x * A2B)),
            "images" => {
                c.images = match value {
                    "min" => Images::Minimum,
                    "all" => Images::All,
                    other => {
                        return Err(MoptError::parse(format!(
                            "{name}: min (the minimum image) or all (every image within the \
                             cutoff), not '{other}'"
                        )))
                    }
                }
            }
            "r0" | "r0scale" | "beta" if kind != Kind::Coordination => {
                return Err(wrong_kind(key, "cn"));
            }
            "r0" => c.radius = CountRadius::Fixed(num(&name, value)? * A2B),
            "r0scale" => c.radius = CountRadius::Scale(num(&name, value)?),
            "beta" => c.beta = num(&name, value)? / A2B,
            "ref" | "edge" if kind != Kind::Dihedral => return Err(wrong_kind(key, "dihedral")),
            "ref" => c.reference = Some(num(&name, value)? * DEG),
            "edge" => c.edge = num(&name, value)? * DEG,
            other => {
                return Err(MoptError::parse(format!(
                    "{opt} {word}: unknown key '{other}' (gamma, alpha, span, n, calib, target, \
                     width, min, max, k, soft, weight, p, cut, images, r0, r0scale, beta, ref, \
                     edge; of the bias: norm, sched, over)"
                )))
            }
        }
    }
    c.strength = match (gamma, alpha) {
        (Some(_), Some(_)) => {
            return Err(MoptError::parse(format!(
                "{opt} {word}: gamma= (kJ/mol) or alpha= (Hartree per Bohr, per radian, or per \
                 unit of a coordination number), not both"
            )))
        }
        (Some(g), None) => Some(SpecStrength::Gamma(g, calibration)),
        (None, _) if calibration.is_some() => {
            return Err(MoptError::parse(format!(
                "{opt} {word}: span=, n=, and calib= say what gamma= means; they need a gamma"
            )))
        }
        (None, a) => a.map(SpecStrength::Alpha),
    };
    if lower.is_some() || upper.is_some() || k.is_some() || soft.is_some() {
        let Some(k) = k else {
            return Err(MoptError::parse(format!(
                "{opt} {word}: a wall (min=, max=) needs k= (Hartree per squared Bohr, radian, \
                 or unit of a coordination number)"
            )));
        };
        c.wall = Some(Wall {
            lower,
            upper,
            k,
            soft: soft.unwrap_or(kind.default_width()),
        });
    }
    Ok(c)
}

/// `-af KIND GROUP GROUP [...] [key=value ...] [+ KIND ...] [KIND ...]`: artificial forces
/// and walls on coordinates. A kind word starts a bias, `+` joins the next component to the
/// bias before it. Lengths in Angstrom, angles in degrees, `gamma` in kJ/mol, `alpha` and
/// `k` in atomic units.
fn parse_af(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut biases: Vec<Vec<ComponentWords<'_>>> = Vec::new();
    let mut joined = false;
    for token in t {
        let token = token.trim();
        if token == "+" {
            if biases.is_empty() || joined {
                return Err(MoptError::parse(format!(
                    "{opt}: '+' joins a component to the one before it"
                )));
            }
            joined = true;
        } else if let Some(kind) = Kind::parse(token) {
            let component = ComponentWords {
                kind,
                groups: Vec::new(),
                keys: Vec::new(),
            };
            match biases.last_mut() {
                Some(bias) if joined => bias.push(component),
                _ => biases.push(vec![component]),
            }
            joined = false;
        } else {
            let current = biases.last_mut().and_then(|b| b.last_mut());
            let Some(component) = current.filter(|_| !joined) else {
                return Err(MoptError::parse(format!(
                    "{opt}: '{token}' where a kind of coordinate is expected ({})",
                    Kind::ALL.map(|k| k.1).join(", ")
                )));
            };
            match key_value(token) {
                Some(pair) => component.keys.push(pair),
                None if component.keys.is_empty() => component.groups.push(token),
                None => {
                    return Err(MoptError::parse(format!(
                        "{opt} {}: the atoms '{token}' come after a key=value argument (a new \
                         bias starts with its kind, a joined component with '+')",
                        component.kind.word()
                    )))
                }
            }
        }
    }
    if joined {
        return Err(MoptError::parse(format!("{opt}: nothing after '+'")));
    }
    let mut out = Vec::new();
    for words in &biases {
        let norm = match bias_key(opt, words, "norm")? {
            None => None,
            Some(word) => Some(Norm::parse(word).ok_or_else(|| {
                MoptError::parse(format!("{opt}: norm= is one of {}", Norm::WORDS))
            })?),
        };
        let schedule = schedule_of(
            opt,
            bias_key(opt, words, "sched")?,
            bias_key(opt, words, "over")?,
            words[0].kind.unit(),
        )?;
        let components = words
            .iter()
            .map(|w| af_component(opt, w))
            .collect::<MoptResult<Vec<_>>>()?;
        let spec = ForceSpec {
            name: "artificial_force",
            components,
            norm,
            schedule,
        };
        spec.validate()
            .map_err(|e| MoptError::parse(format!("{opt}: {e}")))?;
        // What does nothing is skipped, as the zero constants of the other options.
        let spec = ForceSpec {
            components: spec
                .components
                .into_iter()
                .filter(|c| !c.is_empty())
                .collect(),
            ..spec
        };
        if !spec.components.is_empty() {
            out.push(BiasKind::ArtificialForce(spec));
        }
    }
    Ok(out)
}

/// `-pull F A B [sched=... [over=s]] [F A B ...]`: a constant force `F` (nN) that pulls the
/// atoms or the centroids of the groups `A` and `B` apart, `-F |c_A - c_B|`.
fn parse_pull(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut groups: Vec<(Vec<&str>, Vec<(&str, &str)>)> = Vec::new();
    for token in t {
        let token = token.trim();
        match (key_value(token), groups.last_mut()) {
            (Some(pair), Some(group)) if group.0.len() == 3 => group.1.push(pair),
            (Some(_), _) => {
                return Err(MoptError::parse(format!(
                    "{opt}: '{token}' comes before a force and its two groups of atoms"
                )))
            }
            (None, Some(group)) if group.0.len() < 3 => group.0.push(token),
            (None, _) => groups.push((vec![token], Vec::new())),
        }
    }
    let mut out = Vec::new();
    for (words, keys) in &groups {
        let [force, a, b] = words.as_slice() else {
            return Err(MoptError::parse(format!(
                "{opt} expects groups of 3 arguments: the force (nN) and two atoms or groups \
                 of atoms"
            )));
        };
        let force = num(opt, force)?;
        let (mut sched, mut over) = (None, None);
        for &(key, value) in keys {
            match key {
                "sched" => sched = Some(value),
                "over" => over = Some(value),
                other => {
                    return Err(MoptError::parse(format!(
                        "{opt}: unknown key '{other}' (sched, over)"
                    )))
                }
            }
        }
        let mut component = ComponentSpec::new(Kind::Centroid, vec![atoms(a)?, atoms(b)?]);
        // A positive force pulls apart: it raises the distance, so alpha = -F.
        component.strength = Some(SpecStrength::Alpha(-force * 1000.0 * Units::PN_TO_AU_FORCE));
        let spec = ForceSpec {
            name: "pulling_force",
            components: vec![component],
            norm: None,
            schedule: schedule_of(opt, sched, over, A2B)?,
        };
        spec.validate()
            .map_err(|e| MoptError::parse(format!("{opt}: {e}")))?;
        if force != 0.0 {
            out.push(BiasKind::ArtificialForce(spec));
        }
    }
    Ok(out)
}

/// The words of one term of `-orient`: its form, its arguments, and its keys.
type OrientWords<'a> = (&'a str, Vec<&'a str>, Vec<(&'a str, &'a str)>);

/// `-orient cone K THETA A B P Q [soft=DEG]` and `-orient axis K A B P Q`: the direction
/// from the group `B` to the group `A` is kept within `THETA` degrees of the axis from `P`
/// to `Q`, or `A` on the line through `B` along that axis (`K` in Hartree/rad^2 and
/// Hartree/Bohr^2).
fn parse_orient(opt: &'static str, t: &[String]) -> MoptResult<Vec<BiasKind>> {
    let mut terms: Vec<OrientWords<'_>> = Vec::new();
    for token in t {
        let token = token.trim();
        if matches!(token, "cone" | "axis") {
            terms.push((token, Vec::new(), Vec::new()));
            continue;
        }
        let Some(term) = terms.last_mut() else {
            return Err(MoptError::parse(format!(
                "{opt}: '{token}' where cone or axis is expected"
            )));
        };
        match key_value(token) {
            Some(pair) => term.2.push(pair),
            None => term.1.push(token),
        }
    }
    let approach = |w: &[&str]| -> MoptResult<Approach> {
        Ok(Approach {
            a: atoms(w[0])?,
            b: atoms(w[1])?,
            p: atoms(w[2])?,
            q: atoms(w[3])?,
        })
    };
    let mut out = Vec::new();
    for (form, words, keys) in &terms {
        let mut soft = 2.0;
        for &(key, value) in keys {
            if key != "soft" || *form != "cone" {
                return Err(MoptError::parse(format!(
                    "{opt} {form}: unknown key '{key}' (soft, of a cone)"
                )));
            }
            soft = num(opt, value)?;
        }
        match (*form, words.as_slice()) {
            ("cone", [k, theta, groups @ ..]) if groups.len() == 4 => {
                let (k, theta) = (num(opt, k)?, num(opt, theta)?);
                if !(1.0..=179.0).contains(&theta) || !(soft > 0.0 && soft.is_finite()) {
                    return Err(MoptError::parse(format!(
                        "{opt} cone: the half angle lies between 1 and 179 degrees and soft= \
                         is positive, got {theta} and {soft}"
                    )));
                }
                if k != 0.0 {
                    out.push(BiasKind::OrientCone(Cone {
                        groups: approach(groups)?,
                        k,
                        theta: theta * DEG,
                        soft: soft * DEG,
                    }));
                }
            }
            ("axis", [k, groups @ ..]) if groups.len() == 4 => {
                let k = num(opt, k)?;
                if k != 0.0 {
                    out.push(BiasKind::OrientAxis(Axis {
                        groups: approach(groups)?,
                        k,
                    }));
                }
            }
            _ => {
                return Err(MoptError::parse(format!(
                    "{opt} expects cone K THETA A B P Q (K in Hartree/rad^2, the half angle in \
                     degrees) or axis K A B P Q (K in Hartree/Bohr^2): the group A approaches \
                     the group B, the axis runs from the group P to the group Q"
                )))
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn parses_multioptpy_argument_groups() {
        let kp = parse_bias_option("-kp", &s(&["0.5", "1.2", "1,2", "0.0", "1.0", "2,3"])).unwrap();
        assert_eq!(kp.len(), 1, "zero spring constants are skipped");
        let BiasKind::Distance(d) = &kp[0].kind else {
            panic!("kp")
        };
        assert!((d.r0.start - 1.2 * A2B).abs() < 1e-14);
        assert_eq!(d.a, vec![AtomId::new(0)]);
        assert_eq!(kp[0].label(0), "keep_pot_0");
        assert!(parse_bias_option("-kp", &s(&["0.5", "1.2"])).is_err());
        assert!(parse_bias_option("-wp", &s(&["10", "1", "2", "3,2,1,0"])).is_err());
        let metad = parse_bias_option(
            "-metad",
            &s(&[
                "bond", "1.0", "0.1", "1,2", "dihedral", "1.0", "10", "1,2,3,4",
            ]),
        )
        .unwrap();
        assert_eq!(metad.len(), 1);
        let nrp = parse_bias_option("-nrp", &s(&["8", "14", "1.5", "0.5", "1.0", "0.5"])).unwrap();
        let BiasKind::NanoReactor(n) = &nrp[0].kind else {
            panic!("nrp")
        };
        assert!((n.r1 - 14.0 * A2B).abs() < 1e-12 && n.tau / n.period == 0.75);
        assert!(parse_bias_option("-xyz", &[]).is_err());
        let u = parse_bias_option("-ubias", &s(&["0.1 * dist(1, 2)^2", "x(3)"])).unwrap();
        assert_eq!(u.len(), 2);
        assert!(parse_bias_option("-ubias", &s(&["dist(1)"])).is_err());
    }

    /// Constants for which every energy would be NaN are refused when the option is read,
    /// with the option named.
    #[test]
    fn constants_without_a_real_energy_are_refused() {
        let err = |flag: &str, args: &[&str]| {
            parse_bias_option(flag, &s(args))
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };
        // -akp: sqrt(k / 2 De) is not real for a negative depth or a negative k.
        assert!(err("-akp", &["-0.1", "0.3", "1.0", "1,2"]).contains("-akp"));
        assert!(err("-akp", &["0.1", "-0.3", "1.0", "1,2"]).contains("-akp"));
        assert!(parse_bias_option("-akp", &s(&["0.1", "0.3", "1.0", "1,2"])).is_ok());
        // -vpp: (|r - P| - r0)^p inside the sphere needs an integer order.
        assert!(err("-vpp", &["0.1", "1.0", "0,0,0", "1", "2.5"]).contains("-vpp"));
        assert!(err("-vpp", &["0.1", "1.0", "0,0,0", "1", "0"]).contains("-vpp"));
        assert!(parse_bias_option("-vpp", &s(&["0.1", "1.0", "0,0,0", "1", "3"])).is_ok());
        // -fp: the components take both signs.
        assert!(err("-fp", &["0.1,0,0", "1.5,1,1", "0,0,0", "1"]).contains("-fp"));
        assert!(parse_bias_option("-fp", &s(&["0.1,0,0", "2,1.5,1", "0,0,0", "1"])).is_ok());
    }

    /// The parsed values that produced NaN before they were refused.
    #[test]
    fn the_refused_constants_did_give_nan() {
        use crate::domain::{positions, Angstrom, Element, SpinCharge};
        use crate::pes::TermContext;
        let sys = MolecularSystem::new(
            vec![Element::H, Element::H],
            &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        let ctx = TermContext::at_iteration(0, &sys);
        let morse = MorseDistance {
            pair: [AtomId::new(0), AtomId::new(1)],
            depth: -0.1,
            k: 0.3,
            r0: 1.0,
        };
        let void = VoidPoint {
            atom: AtomId::new(1),
            point: [0.0; 3],
            k: 0.1,
            r0: 2.0,
            order: 2.5,
        };
        for term in [
            Arc::new(AdBias::new(morse)) as Arc<dyn PesTerm>,
            Arc::new(AdBias::new(void)),
        ] {
            assert!(term.evaluate(&sys, &ctx, false).is_err(), "{}", term.name());
        }
    }

    /// H2P-CH3 with model atoms on two bonds: the carbon atom is named, or it is found.
    #[test]
    fn a_bridge_that_is_not_named_is_found() {
        use crate::domain::{positions, Angstrom, Element, SpinCharge};
        let sys = MolecularSystem::new(
            [46, 15, 6, 1, 1]
                .map(|z| Element::from_atomic_number(z).unwrap())
                .to_vec(),
            &positions::<Angstrom>(&[
                [0.0, 0.0, -2.3],
                [0.0, 0.0, 0.0],
                [1.75, 0.0, 0.6],
                [-0.67, 1.16, 0.45],
                [-0.67, -1.16, 0.45],
            ]),
            SpinCharge::default(),
            None,
        )
        .unwrap();
        let found = |others: &str| {
            let t: Vec<String> = ["1", "10", "0", "0", "2.5", "1", "1", "2,4", others, "0"]
                .map(String::from)
                .to_vec();
            let BiasKind::SoftBodies(list) = parse_soft_body("-softbody", &t).unwrap().remove(0)
            else {
                unreachable!()
            };
            unnamed_neighbours(&sys, &list)
        };
        assert_eq!(found("5"), [(1, vec![2])]);
        assert!(found("3,5").is_empty());
    }

    /// `-af`, `-pull`, and `-orient`: the words, the units, what is skipped, and the errors.
    #[test]
    fn artificial_forces_pulls_and_orientations_are_read() {
        let af = parse_bias_option(
            "-af",
            &s(&[
                "wmean",
                "1-3",
                "4,5",
                "gamma=100",
                "p=8",
                "cut=4,6",
                "+",
                "centroid",
                "1-3",
                "4,5",
                "alpha=0.002",
                "dihedral",
                "1",
                "2",
                "3",
                "4",
                "gamma=15",
                "n=2",
                "target=-120",
                "width=3",
            ]),
        )
        .unwrap();
        assert_eq!(af.len(), 2, "a kind starts a bias, '+' joins a component");
        assert_eq!(af[1].label(1), "artificial_force_1");
        let BiasKind::ArtificialForce(first) = &af[0].kind else {
            panic!("af")
        };
        assert_eq!(first.components.len(), 2);
        let c = &first.components[0];
        assert_eq!(c.p, 8.0);
        assert_eq!(c.cut, Some([4.0 * A2B, 6.0 * A2B]));
        assert_eq!(c.strength, Some(SpecStrength::Gamma(100.0, None)));
        assert_eq!(
            first.components[1].strength,
            Some(SpecStrength::Alpha(0.002))
        );
        let BiasKind::ArtificialForce(second) = &af[1].kind else {
            panic!("af")
        };
        let d = &second.components[0];
        assert_eq!(
            d.strength,
            Some(SpecStrength::Gamma(
                15.0,
                Some(Calibration::Multiplicity(2.0))
            ))
        );
        // Angles are written in degrees.
        assert_eq!(d.target, Some(Target::Fixed(-120.0 * DEG)));
        assert_eq!(d.width, Some(3.0 * DEG));
        // A force of zero without a wall is no term; with a wall it is one.
        let none = parse_bias_option("-af", &s(&["wmean", "1", "2", "gamma=0"])).unwrap();
        assert!(none.is_empty());
        let wall = ["pairs", "1-3", "4,5", "min=1.2", "k=0.5"];
        assert_eq!(parse_bias_option("-af", &s(&wall)).unwrap().len(), 1);
        // The errors name the option and what is wrong.
        let refused: [(&[&str], &str); 14] = [
            (&["wmean", "1-3", "4,5", "6", "gamma=100"], "norm="),
            (&["wmean", "1", "2", "gamma=1", "alpha=1"], "not both"),
            (&["cn", "1", "2", "gamma=10"], "span="),
            (&["wmean", "1", "2", "gamma=1", "images=all"], "cut="),
            (&["wmean", "1", "2", "gamma=1", "colour=3"], "unknown key"),
            (&["1", "2", "gamma=1"], "kind of coordinate"),
            (&["wmean", "1", "2", "gamma=1", "+"], "nothing after"),
            (&["pair", "1,2", "3", "gamma=1"], "two atoms"),
            (&["angle", "1", "2", "gamma=1"], "three groups"),
            (
                &["wmean", "1", "2", "gamma=5", "sched=0:1,0:2"],
                "increasing",
            ),
            (
                &["wmean", "1", "2", "gamma=5", "sched=2:1,3:0", "over=s"],
                "argon",
            ),
            (&["centroid", "1", "2", "gamma=1", "p=4"], "is for wmean"),
            (&["centroid", "1", "2", "span=2"], "need a gamma"),
            (&["wmean", "1", "2", "gamma=1", "weight=2"], "norm=weights"),
        ];
        for (words, needle) in refused {
            let e = parse_bias_option("-af", &s(words)).unwrap_err().to_string();
            assert!(e.contains("-af") && e.contains(needle), "{words:?}: {e}");
        }
        // Three fragments with the word.
        let three = ["wmean", "1-3", "4,5", "6", "gamma=100", "norm=fragments"];
        let BiasKind::ArtificialForce(spec) =
            &parse_bias_option("-af", &s(&three)).unwrap()[0].kind
        else {
            panic!("af")
        };
        assert_eq!(spec.norm, Some(Norm::Fragments));

        // -pull: nanonewton, a positive force raises the distance.
        let pull = parse_bias_option(
            "-pull",
            &s(&[
                "2.0",
                "1",
                "12",
                "-1.5",
                "1-3",
                "7-9",
                "sched=0:0,100:1",
                "0",
                "1",
                "2",
            ]),
        )
        .unwrap();
        assert_eq!(pull.len(), 2, "a force of zero is skipped");
        assert_eq!(pull[0].label(0), "pulling_force_0");
        let BiasKind::ArtificialForce(spec) = &pull[0].kind else {
            panic!("pull")
        };
        assert_eq!(
            spec.components[0].strength,
            Some(SpecStrength::Alpha(-2.0 * 1000.0 * Units::PN_TO_AU_FORCE))
        );
        let BiasKind::ArtificialForce(ramped) = &pull[1].kind else {
            panic!("pull")
        };
        assert!(ramped.schedule.is_some() && spec.schedule.is_none());
        for (words, needle) in [
            (&["2.0", "1"][..], "groups of 3"),
            (&["sched=0:1", "2", "1", "2"][..], "comes before"),
            (&["2.0", "1", "2", "gamma=3"][..], "unknown key"),
        ] {
            let e = parse_bias_option("-pull", &s(words))
                .unwrap_err()
                .to_string();
            assert!(e.contains("-pull") && e.contains(needle), "{words:?}: {e}");
        }

        // -orient: a cone and an axis; a constant of zero is skipped.
        let orient = parse_bias_option(
            "-orient",
            &s(&[
                "cone", "0.5", "30", "1", "2", "3", "2", "soft=1", "axis", "0.3", "1", "2", "3",
                "2", "axis", "0", "1", "2", "3", "2",
            ]),
        )
        .unwrap();
        assert_eq!(orient.len(), 2);
        let BiasKind::OrientCone(cone) = &orient[0].kind else {
            panic!("cone")
        };
        assert!((cone.theta - 30.0 * DEG).abs() < 1e-15 && (cone.soft - DEG).abs() < 1e-15);
        for words in [
            &["cone", "0.5", "0", "1", "2", "3", "2"][..],
            &["cone", "0.5", "30", "1", "2", "3"][..],
            &["0.5", "30", "1", "2", "3", "2"][..],
            &["axis", "0.5", "1", "2", "3", "2", "soft=1"][..],
        ] {
            let e = parse_bias_option("-orient", &s(words))
                .unwrap_err()
                .to_string();
            assert!(e.contains("-orient"), "{words:?}: {e}");
        }
    }

    #[derive(Debug)]
    struct Zero;

    impl BiasBuilder for Zero {
        fn build(&self, _sys: &MolecularSystem) -> MoptResult<Arc<dyn PesTerm>> {
            Ok(Arc::new(AdBias::new(
                ExpressionBias::parse("0 * dist(1, 2)").unwrap(),
            )))
        }
    }

    #[test]
    fn user_options_can_be_registered() {
        let mut r = BiasRegistry::new();
        let parser: CustomBiasParser =
            Arc::new(|t: &[String]| Ok(t.iter().map(|_| Arc::new(Zero) as _).collect()));
        r.register("-zero", "zero_pot", parser.clone()).unwrap();
        assert!(r.register("-kp", "x", parser.clone()).is_err());
        assert!(r.register("-zero", "y", parser).is_err());
        let specs = r.parse_option("-zero", &s(&["a", "b"])).unwrap();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[1].label(1), "zero_pot_1");
        assert!(r.options().iter().any(|o| o.0 == "-zero"));
    }
}
