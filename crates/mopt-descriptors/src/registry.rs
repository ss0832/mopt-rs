//! The registry of the descriptors: for each its name, class, inputs, outputs and unit, whether
//! and where it is differentiable, how its coordinate derivatives are obtained, what it is for,
//! its parameters with their defaults, and its source; printable as a table
//! ([`table_markdown`]) for the documentation and for `run_descriptors -desc_list`.
//!
//! The geometric and steric descriptors, and the descriptors of the size and shape of the
//! molecule and the radial codes, are computed by [`crate::eval::evaluate`] over any
//! [`crate::Real`], so their derivatives are those of automatic differentiation; the
//! descriptors of the molecular graph (constitutional, topological, autocorrelations, BCUT)
//! by [`crate::graph_eval`] from a [`crate::graph::MolGraph`] (piecewise constant in the
//! coordinates: no derivatives); the electronic ones come from the orbitals of a calculator
//! ([`crate::electronic`], [`crate::cpsa`], [`crate::reactivity`]) and their coordinate
//! derivatives are finite differences of whole calculations (marked as such here). The
//! descriptors of the molecule as a whole are listed in [`crate::registry_molecular`].
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::elements::{ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM, PROBE_RADIUS_ANGSTROM};

/// The class of a descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// The mean plane and planarity of a ring.
    Ring,
    /// Aromaticity indices from bond lengths.
    Aromaticity,
    /// Puckering coordinates.
    Puckering,
    /// Substituents and biaryls.
    Substituent,
    /// Contacts of two rings (pi stacking).
    Stacking,
    /// Contacts of a ring with an atom (CH-pi, cation-pi).
    Contact,
    /// A metal over a ring.
    MetalRing,
    /// Pyramidalization.
    Pyramidalization,
    /// Solvent-accessible areas.
    Surface,
    /// Steric size of ligands and substituents.
    Sterics,
    /// Electronic: charges and populations.
    Charges,
    /// Electronic: bond orders and delocalization.
    Delocalization,
    /// Electronic: multicentre (ring) indices.
    RingElectronic,
    /// Electronic: moments and potentials.
    Moments,
    /// Electronic: frontier orbitals and conceptual DFT.
    Conceptual,
    /// Counts and sums over the atoms, bonds and rings of the graph.
    Constitutional,
    /// Topological indices of the graph.
    Topological,
    /// Autocorrelations of atomic properties over topological distances.
    Autocorrelation,
    /// BCUT eigenvalues of the Burden matrix with atomic properties.
    Bcut,
    /// Size and shape of the molecule (inertia, gyration, extent).
    Shape,
    /// 3D-MoRSE codes.
    Morse,
    /// Radial distribution function codes.
    Rdf,
    /// Electronic: autocorrelations of charges and Fukui functions.
    ElectronicAutocorrelation,
    /// Electronic: BCUT with charges and Fukui functions.
    ElectronicBcut,
    /// Electronic: 3D-MoRSE code weighted by charges.
    ElectronicMorse,
    /// Electronic: charged partial surface areas.
    Cpsa,
    /// Electronic: statistics of the atomic charges.
    ChargeStatistics,
    /// Electronic: further global and local reactivity descriptors.
    Reactivity,
}

impl Class {
    /// The name in tables.
    pub fn label(self) -> &'static str {
        match self {
            Self::Ring => "ring",
            Self::Aromaticity => "aromaticity",
            Self::Puckering => "puckering",
            Self::Substituent => "substituent",
            Self::Stacking => "stacking",
            Self::Contact => "contact",
            Self::MetalRing => "metal-ring",
            Self::Pyramidalization => "pyramidalization",
            Self::Surface => "surface",
            Self::Sterics => "sterics",
            Self::Charges => "charges",
            Self::Delocalization => "bond orders",
            Self::RingElectronic => "ring (electronic)",
            Self::Moments => "moments",
            Self::Conceptual => "conceptual DFT",
            Self::Constitutional => "constitutional",
            Self::Topological => "topological",
            Self::Autocorrelation => "autocorrelation",
            Self::Bcut => "bcut",
            Self::Shape => "shape",
            Self::Morse => "morse",
            Self::Rdf => "rdf",
            Self::ElectronicAutocorrelation => "electronic-autocorrelation",
            Self::ElectronicBcut => "electronic-bcut",
            Self::ElectronicMorse => "electronic-morse",
            Self::Cpsa => "cpsa",
            Self::ChargeStatistics => "charge-statistics",
            Self::Reactivity => "reactivity",
        }
    }

    /// Whether the class is computed from the orbitals of a calculator.
    pub fn electronic(self) -> bool {
        matches!(
            self,
            Self::Charges
                | Self::Delocalization
                | Self::RingElectronic
                | Self::Moments
                | Self::Conceptual
                | Self::ElectronicAutocorrelation
                | Self::ElectronicBcut
                | Self::ElectronicMorse
                | Self::Cpsa
                | Self::ChargeStatistics
                | Self::Reactivity
        )
    }

    /// Whether the class is computed from the molecular graph alone ([`crate::graph_eval`]).
    pub fn graph(self) -> bool {
        matches!(
            self,
            Self::Constitutional | Self::Topological | Self::Autocorrelation | Self::Bcut
        )
    }

    /// Whether the class is one of the descriptors of the molecule as a whole of
    /// [`crate::registry_molecular`] (from the structure or electronic).
    pub fn molecular(self) -> bool {
        self.graph()
            || matches!(
                self,
                Self::Shape
                    | Self::Morse
                    | Self::Rdf
                    | Self::ElectronicAutocorrelation
                    | Self::ElectronicBcut
                    | Self::ElectronicMorse
                    | Self::Cpsa
                    | Self::ChargeStatistics
                    | Self::Reactivity
            )
    }
}

/// An input of a descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arg {
    /// The atoms of a ring in the order around it (at least three).
    Ring,
    /// The atoms of a chain in their order (at least three).
    Path,
    /// One atom.
    Atom,
    /// One atom, or several standing for their centroid.
    Point,
    /// A set of atoms (a ligand, a substituent, the surroundings).
    Atoms,
    /// Pairs of atoms (bonds): `a b c d` for the pairs `a-b` and `c-d`.
    Pairs,
}

impl Arg {
    /// The name in tables and messages.
    pub fn label(self) -> &'static str {
        match self {
            Self::Ring => "ring",
            Self::Path => "path",
            Self::Atom => "atom",
            Self::Point => "point",
            Self::Atoms => "atoms",
            Self::Pairs => "pairs",
        }
    }
}

/// The unit of a descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// Bohr (shown in Angstrom).
    Length,
    /// Radian (shown in degrees).
    Angle,
    /// Bohr^2 (shown in Angstrom^2).
    Area,
    /// Dimensionless.
    Number,
    /// Percent.
    Percent,
    /// Elementary charges (charges, populations).
    Charge,
    /// Hartree (shown in eV).
    Energy,
    /// e Bohr (shown in Debye).
    Dipole,
    /// e Bohr^2 (shown in Debye Angstrom).
    Quadrupole,
    /// Hartree per e (atomic units).
    Potential,
    /// Atomic mass units (u, g/mol).
    Mass,
    /// Bohr^3 (shown in Angstrom^3): volumes and polarizabilities.
    Volume,
    /// u Bohr^2 (shown in u Angstrom^2): moments of inertia.
    Inertia,
    /// 1 / (u Bohr^2) (shown per u Angstrom^2).
    InverseInertia,
    /// u^2 / Bohr^2 (shown in u^2 / Angstrom^2): gravitational indices.
    Gravitation,
    /// Per Hartree (shown per eV): softness.
    InverseEnergy,
    /// A unit of the weights of a descriptor, the same in both columns (e.g. `u^2`,
    /// `angstrom^6` for autocorrelations of masses and volumes).
    Custom(&'static str),
}

/// Debye per e Bohr.
pub const DEBYE_PER_AU: f64 = 2.541_746_473;
/// eV per Hartree (CODATA 2018).
pub const EV_PER_HARTREE: f64 = 27.211_386_245_988;

impl Unit {
    /// The unit of the values of the crate (atomic units).
    pub fn atomic(self) -> &'static str {
        match self {
            Self::Length => "bohr",
            Self::Angle => "rad",
            Self::Area => "bohr^2",
            Self::Number => "",
            Self::Percent => "%",
            Self::Charge => "e",
            Self::Energy => "hartree",
            Self::Dipole => "e bohr",
            Self::Quadrupole => "e bohr^2",
            Self::Potential => "hartree/e",
            Self::Mass => "u",
            Self::Volume => "bohr^3",
            Self::Inertia => "u bohr^2",
            Self::InverseInertia => "1/(u bohr^2)",
            Self::Gravitation => "u^2/bohr^2",
            Self::InverseEnergy => "1/hartree",
            Self::Custom(u) => u,
        }
    }

    /// The unit shown to users and the factor from the atomic unit to it.
    pub fn shown(self) -> (&'static str, f64) {
        match self {
            Self::Length => ("angstrom", BOHR_TO_ANGSTROM),
            Self::Angle => ("deg", 180.0 / core::f64::consts::PI),
            Self::Area => ("angstrom^2", BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM),
            Self::Energy => ("ev", EV_PER_HARTREE),
            Self::Dipole => ("debye", DEBYE_PER_AU),
            Self::Quadrupole => ("debye angstrom", DEBYE_PER_AU * BOHR_TO_ANGSTROM),
            Self::Volume => (
                "angstrom^3",
                BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM,
            ),
            Self::Inertia => ("u angstrom^2", BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM),
            Self::InverseInertia => (
                "1/(u angstrom^2)",
                1.0 / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM),
            ),
            Self::Gravitation => (
                "u^2/angstrom^2",
                1.0 / (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM),
            ),
            Self::InverseEnergy => ("1/ev", 1.0 / EV_PER_HARTREE),
            other => (other.atomic(), 1.0),
        }
    }
}

/// How the coordinate derivatives of a descriptor are obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Derivatives {
    /// Exact, by automatic differentiation of the formula (gradients and Hessians).
    Automatic,
    /// Central finite differences of whole calculations.
    FiniteDifferences,
    /// None: a function of the bond graph (piecewise constant in the coordinates).
    None,
}

impl Derivatives {
    /// The name in tables.
    pub fn label(self) -> &'static str {
        match self {
            Self::Automatic => "AD",
            Self::FiniteDifferences => "finite differences",
            Self::None => "none (bond graph)",
        }
    }
}

/// What a descriptor is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// A collective variable of a bias (`-ubias`, umbrella sampling, metadynamics).
    CollectiveVariable,
    /// An objective or constraint of an optimization.
    Objective,
    /// A feature of a structure (output, models).
    Feature,
}

impl Use {
    /// The name in tables.
    pub fn label(self) -> &'static str {
        match self {
            Self::CollectiveVariable => "CV",
            Self::Objective => "objective",
            Self::Feature => "feature",
        }
    }
}

/// A parameter of a descriptor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Param {
    /// Its name (`name=value` in options).
    pub name: &'static str,
    /// Its default, in atomic units.
    pub default: f64,
    /// What it is, with its unit.
    pub meaning: &'static str,
}

/// One descriptor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Descriptor {
    /// Its name (also the function of `-ubias`).
    pub name: &'static str,
    /// Its class.
    pub class: Class,
    /// Its inputs, in order.
    pub args: &'static [Arg],
    /// The names of its components (one empty name for a scalar).
    pub components: &'static [&'static str],
    /// Its unit.
    pub unit: Unit,
    /// `"smooth"`, or where it is not differentiable.
    pub smoothness: &'static str,
    /// How its coordinate derivatives are obtained.
    pub derivatives: Derivatives,
    /// What it is for.
    pub uses: &'static [Use],
    /// Its parameters.
    pub params: &'static [Param],
    /// What it is.
    pub summary: &'static str,
    /// The paper it follows.
    pub source: &'static str,
}

impl Descriptor {
    /// Whether it has one component.
    pub fn scalar(&self) -> bool {
        self.components.len() == 1
    }

    /// Whether it is a function of the expressions of `-ubias` (its name then a reserved word
    /// there): every scalar geometric and steric descriptor, and of the descriptors of the
    /// molecule as a whole only those of [`EXPRESSION_FUNCTIONS`].
    pub fn expression_function(&self) -> bool {
        !self.class.electronic()
            && !self.class.graph()
            && self.scalar()
            && (!self.class.molecular() || EXPRESSION_FUNCTIONS.contains(&self.name))
    }

    /// The defaults of its parameters.
    pub fn defaults(&self) -> Vec<f64> {
        self.params.iter().map(|p| p.default).collect()
    }

    /// Its parameters with the defaults replaced by `overrides` (`(name, value)`, atomic
    /// units); names it does not have are ignored.
    pub fn parameters(&self, overrides: &[(String, f64)]) -> Vec<f64> {
        self.params
            .iter()
            .map(|p| {
                overrides
                    .iter()
                    .rev()
                    .find(|(n, _)| n == p.name)
                    .map_or(p.default, |(_, v)| *v)
            })
            .collect()
    }
}

/// The descriptors of the molecule as a whole that are functions of `-ubias` (few, as each
/// name becomes a reserved word of the expressions).
pub const EXPRESSION_FUNCTIONS: &[&str] = &["radius_of_gyration", "npr1", "npr2", "asphericity"];

pub(crate) const SMOOTH: &str = "smooth";
pub(crate) const CV: &[Use] = &[Use::CollectiveVariable, Use::Objective, Use::Feature];
pub(crate) const FEATURE: &[Use] = &[Use::Feature];
const RING: &[Arg] = &[Arg::Ring];
const TWO_RINGS: &[Arg] = &[Arg::Ring, Arg::Ring];
pub(crate) const SCALAR: &[&str] = &[""];
const XYZ: &[&str] = &["x", "y", "z"];
pub(crate) const NONE: &[Param] = &[];

const CP: &str = "D. Cremer, J. A. Pople, J. Am. Chem. Soc. 1975, 97, 1354 (10.1021/ja00839a011)";
const HOMA: &str = "J. Kruszewski, T. M. Krygowski, Tetrahedron Lett. 1972, 13, 3839 \
                    (10.1016/S0040-4039(01)94175-9); T. M. Krygowski, J. Chem. Inf. Comput. Sci. \
                    1993, 33, 70 (10.1021/ci00011a011)";
const HOMA_PARTS: &str = "T. M. Krygowski, M. Cyranski, Tetrahedron 1996, 52, 1713 \
                          (10.1016/0040-4020(95)01007-6)";
const JANIAK: &str = "C. Janiak, J. Chem. Soc., Dalton Trans. 2000, 3885 (10.1039/B003010O)";
const SHRAKE: &str = "A. Shrake, J. A. Rupley, J. Mol. Biol. 1973, 79, 351 \
                      (10.1016/0022-2836(73)90011-9)";
const TOLMAN: &str = "C. A. Tolman, Chem. Rev. 1977, 77, 313 (10.1021/cr60307a002)";
const SOLID: &str = "I. A. Guzei, M. Wendt, Dalton Trans. 2006, 3991 (10.1039/B605102B)";
const VBUR: &str = "A. Poater et al., Eur. J. Inorg. Chem. 2009, 1759 (10.1002/ejic.200801160)";
const STERIMOL: &str = "A. Verloop, W. Hoogenstraaten, J. Tipker, in Drug Design, vol. VII \
                        (Academic Press, 1976), 165 (10.1016/B978-0-12-060307-7.50010-9)";
const MULLIKEN: &str = "R. S. Mulliken, J. Chem. Phys. 1955, 23, 1833 (10.1063/1.1740588)";
const LOEWDIN: &str = "P.-O. Loewdin, J. Chem. Phys. 1950, 18, 365 (10.1063/1.1747632)";
const DI: &str = "X. Fradera, M. A. Austen, R. F. W. Bader, J. Phys. Chem. A 1999, 103, 304 \
                  (10.1021/jp983362q); Loewdin atoms";
const PARR: &str = "R. G. Parr, W. Yang, Density-Functional Theory of Atoms and Molecules (1989)";
const FUKUI: &str =
    "W. Yang, W. J. Mortier, J. Am. Chem. Soc. 1986, 108, 5708 (10.1021/ja00279a008)";

const BETA_ANGLE: &[Param] = &[Param {
    name: "beta",
    default: 500.0,
    meaning: "sharpness of the smooth maximum (1/rad)",
}];
pub(crate) const BETA_LENGTH: &[Param] = &[Param {
    name: "beta",
    default: 100.0,
    meaning: "sharpness of the smooth maximum (1/bohr)",
}];
const SURFACE: &[Param] = &[
    Param {
        name: "probe",
        default: PROBE_RADIUS_ANGSTROM * ANGSTROM_TO_BOHR,
        meaning: "radius of the solvent probe (bohr; 1.4 angstrom)",
    },
    Param {
        name: "width",
        default: 0.05 * ANGSTROM_TO_BOHR,
        meaning: "width of the smooth burial of a surface point (bohr; 0.05 angstrom)",
    },
    Param {
        name: "face_width",
        default: 0.05 * ANGSTROM_TO_BOHR,
        meaning: "width of the smooth step between the faces (bohr; 0.05 angstrom)",
    },
    Param {
        name: "points",
        default: 400.0,
        meaning: "points per atom on the surface",
    },
];
const SOLID_PARAMS: &[Param] = &[
    Param {
        name: "width",
        default: 0.005,
        meaning: "width of the smooth edge of a shadow (in its cosine)",
    },
    Param {
        name: "points",
        default: 4000.0,
        meaning: "directions on the sphere",
    },
];
const VBUR_PARAMS: &[Param] = &[
    Param {
        name: "sphere",
        default: 3.5 * ANGSTROM_TO_BOHR,
        meaning: "radius of the sphere around the metal (bohr; 3.5 angstrom)",
    },
    Param {
        name: "spacing",
        default: 0.1 * ANGSTROM_TO_BOHR,
        meaning: "spacing of the grid (bohr; 0.1 angstrom)",
    },
    Param {
        name: "width",
        default: 0.05 * ANGSTROM_TO_BOHR,
        meaning: "width of the smooth occupancy (bohr; 0.05 angstrom)",
    },
    Param {
        name: "scale",
        default: 1.17,
        meaning: "factor on the van der Waals radii",
    },
];
const STERIMOL_PARAMS: &[Param] = &[
    Param {
        name: "beta",
        default: 100.0,
        meaning: "sharpness of the smooth extrema (1/bohr)",
    },
    Param {
        name: "directions",
        default: 360.0,
        meaning: "directions about the axis for B1",
    },
];

macro_rules! geo {
    ($name:expr, $class:expr, $args:expr, $unit:expr, $smooth:expr, $uses:expr, $params:expr,
     $summary:expr, $source:expr) => {
        Descriptor {
            name: $name,
            class: $class,
            args: $args,
            components: SCALAR,
            unit: $unit,
            smoothness: $smooth,
            derivatives: Derivatives::Automatic,
            uses: $uses,
            params: $params,
            summary: $summary,
            source: $source,
        }
    };
}

macro_rules! elec {
    ($name:expr, $class:expr, $args:expr, $components:expr, $unit:expr, $summary:expr,
     $source:expr) => {
        Descriptor {
            name: $name,
            class: $class,
            args: $args,
            components: $components,
            unit: $unit,
            smoothness: "smooth where the electronic state does not change character",
            derivatives: Derivatives::FiniteDifferences,
            uses: FEATURE,
            params: NONE,
            summary: $summary,
            source: $source,
        }
    };
}

/// The descriptors of rings, contacts, sterics and the electronic ones of 2.4.0.
const BASE: &[Descriptor] = &[
    Descriptor {
        name: "ring_centroid",
        class: Class::Ring,
        args: RING,
        components: XYZ,
        unit: Unit::Length,
        smoothness: SMOOTH,
        derivatives: Derivatives::Automatic,
        uses: FEATURE,
        params: NONE,
        summary: "centroid of the ring atoms",
        source: CP,
    },
    Descriptor {
        name: "ring_normal",
        class: Class::Ring,
        args: RING,
        components: XYZ,
        unit: Unit::Number,
        smoothness: SMOOTH,
        derivatives: Derivatives::Automatic,
        uses: FEATURE,
        params: NONE,
        summary: "unit normal of the mean plane (the atoms run clockwise seen from its side)",
        source: CP,
    },
    geo!(
        "ring_planarity",
        Class::Ring,
        RING,
        Unit::Length,
        "not at a planar ring (value 0)",
        CV,
        NONE,
        "root mean square height of the ring atoms over the mean plane",
        CP
    ),
    geo!(
        "ring_max_deviation",
        Class::Ring,
        RING,
        Unit::Length,
        SMOOTH,
        CV,
        BETA_LENGTH,
        "largest height of a ring atom over the mean plane (smooth maximum)",
        CP
    ),
    geo!(
        "ring_inertia_planarity",
        Class::Ring,
        RING,
        Unit::Number,
        "not where the smallest eigenvalue of the gyration tensor is degenerate",
        CV,
        NONE,
        "normalized inertia defect 2 l1/(l2 + l3) of the gyration tensor (0: planar)",
        "O. K. Smith, Commun. ACM 1961, 4, 168 (10.1145/355578.366316), the eigenvalues"
    ),
    geo!(
        "homa",
        Class::Aromaticity,
        RING,
        Unit::Number,
        SMOOTH,
        CV,
        NONE,
        "harmonic oscillator model of aromaticity, with heteroatom bond types",
        HOMA
    ),
    geo!(
        "homa_en",
        Class::Aromaticity,
        RING,
        Unit::Number,
        SMOOTH,
        CV,
        NONE,
        "EN part of HOMA (mean bond lengths against R_opt, per bond type)",
        HOMA_PARTS
    ),
    geo!(
        "homa_geo",
        Class::Aromaticity,
        RING,
        Unit::Number,
        SMOOTH,
        CV,
        NONE,
        "GEO part of HOMA (alternation of the bond lengths, per bond type)",
        HOMA_PARTS
    ),
    geo!(
        "bird_index",
        Class::Aromaticity,
        RING,
        Unit::Number,
        "not where all Gordy bond orders are equal (value 100)",
        CV,
        NONE,
        "Bird's index I5 (five members) or I6 (six) from Gordy bond orders",
        "C. W. Bird, Tetrahedron 1985, 41, 1409 (10.1016/S0040-4020(01)96543-3); \
         Tetrahedron 1986, 42, 89 (10.1016/S0040-4020(01)87405-6)"
    ),
    geo!(
        "julg_index",
        Class::Aromaticity,
        RING,
        Unit::Number,
        SMOOTH,
        CV,
        NONE,
        "Julg's index 1 - (225/n) sum (1 - R_j/R_mean)^2 (0 for the Kekule ring of 1.33/1.52 \
         angstrom)",
        "A. Julg, P. Francois, Theor. Chim. Acta 1967, 8, 249 (10.1007/BF00527311)"
    ),
    geo!(
        "bla",
        Class::Aromaticity,
        &[Arg::Path],
        Unit::Length,
        SMOOTH,
        CV,
        NONE,
        "bond length alternation along a chain: mean of bonds 1,3,.. less mean of bonds 2,4,..",
        "bond lengths"
    ),
    geo!(
        "ring_bla",
        Class::Aromaticity,
        RING,
        Unit::Length,
        SMOOTH,
        CV,
        NONE,
        "bond length alternation around a ring of an even number of members",
        "bond lengths"
    ),
    geo!(
        "cp_amplitude",
        Class::Puckering,
        RING,
        Unit::Length,
        "not at a planar ring (Q = 0)",
        CV,
        NONE,
        "total puckering amplitude Q of Cremer and Pople",
        CP
    ),
    geo!(
        "cp_theta",
        Class::Puckering,
        RING,
        Unit::Angle,
        "not at Q = 0 nor at an ideal chair (theta 0 or 180)",
        CV,
        NONE,
        "puckering angle theta of a six-membered ring (0/180 chair, 90 boat/twist)",
        CP
    ),
    geo!(
        "cp_phi",
        Class::Puckering,
        RING,
        Unit::Angle,
        "not where q2 = 0; periodic (2 pi)",
        CV,
        NONE,
        "puckering phase phi_2 (rings of five or more members), in [0, 360)",
        CP
    ),
    geo!(
        "substituent_torsion",
        Class::Substituent,
        &[Arg::Ring, Arg::Atom, Arg::Atom],
        Unit::Angle,
        "not where three of the four atoms are collinear",
        CV,
        NONE,
        "torsion ortho-ipso-X-Y of a substituent X-Y (ipso: the ring atom nearest X; ortho: \
         the ring atom before it)",
        "IUPAC torsion angle"
    ),
    geo!(
        "ipso_angle",
        Class::Substituent,
        &[Arg::Ring, Arg::Atom],
        Unit::Angle,
        SMOOTH,
        CV,
        NONE,
        "ring angle at the ipso atom (the ring atom nearest the substituent atom X)",
        "bond angle"
    ),
    geo!(
        "biaryl_torsion",
        Class::Substituent,
        TWO_RINGS,
        Unit::Angle,
        "not where three of the four atoms are collinear",
        CV,
        NONE,
        "torsion A1-A0-B0-B1 about the bond of two rings (A0, B0: the nearest pair; A1, B1: \
         the ring atoms before them)",
        "IUPAC torsion angle"
    ),
    geo!(
        "ring_plane_angle",
        Class::Stacking,
        TWO_RINGS,
        Unit::Angle,
        "not at 0 and 90 degrees",
        CV,
        NONE,
        "angle between the mean planes of two rings, in [0, 90]",
        JANIAK
    ),
    geo!(
        "stack_distance",
        Class::Stacking,
        TWO_RINGS,
        Unit::Length,
        SMOOTH,
        CV,
        NONE,
        "distance between the centroids of two rings",
        JANIAK
    ),
    geo!(
        "stack_height",
        Class::Stacking,
        TWO_RINGS,
        Unit::Length,
        "not where the second centroid lies in the first plane",
        CV,
        NONE,
        "interplanar distance: height of the second centroid over the plane of the first ring",
        JANIAK
    ),
    geo!(
        "stack_offset",
        Class::Stacking,
        TWO_RINGS,
        Unit::Length,
        "not at zero offset",
        CV,
        NONE,
        "horizontal displacement of the second centroid in the plane of the first ring",
        JANIAK
    ),
    geo!(
        "stack_slip_angle",
        Class::Stacking,
        TWO_RINGS,
        Unit::Angle,
        "not at zero offset nor in the plane",
        CV,
        NONE,
        "angle between the centroid-centroid vector and the normal of the first ring",
        JANIAK
    ),
    geo!(
        "ch_pi_distance",
        Class::Contact,
        &[Arg::Ring, Arg::Atom, Arg::Atom],
        Unit::Length,
        SMOOTH,
        CV,
        NONE,
        "CH-pi: distance from H (third input; C second) to the ring centroid",
        "M. Nishio, CrystEngComm 2004, 6, 130 (10.1039/B313104A)"
    ),
    geo!(
        "ch_pi_height",
        Class::Contact,
        &[Arg::Ring, Arg::Atom, Arg::Atom],
        Unit::Length,
        "not where H lies in the plane",
        CV,
        NONE,
        "CH-pi: height of H over the ring plane",
        "M. Nishio, CrystEngComm 2004, 6, 130 (10.1039/B313104A)"
    ),
    geo!(
        "ch_pi_angle",
        Class::Contact,
        &[Arg::Ring, Arg::Atom, Arg::Atom],
        Unit::Angle,
        "not at 180 degrees",
        CV,
        NONE,
        "CH-pi: angle C-H...centroid at H",
        "M. Nishio, CrystEngComm 2004, 6, 130 (10.1039/B313104A)"
    ),
    geo!(
        "cation_pi_distance",
        Class::Contact,
        &[Arg::Ring, Arg::Point],
        Unit::Length,
        SMOOTH,
        CV,
        NONE,
        "cation-pi: distance from the ion (an atom or a centroid) to the ring centroid",
        "J. C. Ma, D. A. Dougherty, Chem. Rev. 1997, 97, 1303 (10.1021/cr9603744)"
    ),
    geo!(
        "cation_pi_angle",
        Class::Contact,
        &[Arg::Ring, Arg::Point],
        Unit::Angle,
        "not on the normal (0) nor in the plane",
        CV,
        NONE,
        "cation-pi: angle between centroid->ion and the ring normal, in [0, 90]",
        "J. C. Ma, D. A. Dougherty, Chem. Rev. 1997, 97, 1303 (10.1021/cr9603744)"
    ),
    geo!(
        "metal_ring_distance",
        Class::MetalRing,
        &[Arg::Ring, Arg::Atom],
        Unit::Length,
        SMOOTH,
        CV,
        NONE,
        "distance from the metal to the ring centroid",
        "geometry of pi complexes"
    ),
    geo!(
        "metal_ring_height",
        Class::MetalRing,
        &[Arg::Ring, Arg::Atom],
        Unit::Length,
        "not where the metal lies in the plane",
        CV,
        NONE,
        "distance from the metal to the mean plane of the ring",
        "geometry of pi complexes"
    ),
    geo!(
        "metal_ring_slip",
        Class::MetalRing,
        &[Arg::Ring, Arg::Atom],
        Unit::Length,
        "not at zero slip",
        CV,
        NONE,
        "slip: distance from the centroid to the projection of the metal on the plane",
        "geometry of pi complexes"
    ),
    geo!(
        "metal_ring_mean",
        Class::MetalRing,
        &[Arg::Ring, Arg::Atom],
        Unit::Length,
        SMOOTH,
        CV,
        NONE,
        "mean distance from the metal to the ring atoms",
        "geometry of pi complexes"
    ),
    geo!(
        "metal_ring_spread",
        Class::MetalRing,
        &[Arg::Ring, Arg::Atom],
        Unit::Length,
        "not at zero spread",
        CV,
        NONE,
        "standard deviation of the metal-ring atom distances",
        "geometry of pi complexes"
    ),
    geo!(
        "poav",
        Class::Pyramidalization,
        &[Arg::Atom, Arg::Atoms],
        Unit::Angle,
        "not at a planar centre (value 0)",
        CV,
        NONE,
        "POAV1 pyramidalization angle of a centre with three neighbours (second input)",
        "R. C. Haddon, J. Am. Chem. Soc. 1986, 108, 2837 (10.1021/ja00271a009)"
    ),
    geo!(
        "face_area_up",
        Class::Surface,
        &[Arg::Ring, Arg::Atoms],
        Unit::Area,
        SMOOTH,
        CV,
        SURFACE,
        "solvent-accessible area of the ring atoms on the side of the normal (second input: \
         the atoms that bury them)",
        SHRAKE
    ),
    geo!(
        "face_area_down",
        Class::Surface,
        &[Arg::Ring, Arg::Atoms],
        Unit::Area,
        SMOOTH,
        CV,
        SURFACE,
        "solvent-accessible area of the ring atoms on the other side",
        SHRAKE
    ),
    geo!(
        "cone_angle",
        Class::Sterics,
        &[Arg::Atom, Arg::Atom, Arg::Atoms],
        Unit::Angle,
        SMOOTH,
        CV,
        BETA_ANGLE,
        "cone angle at the metal (first input) about the axis to the donor (second) holding \
         the ligand atoms (third), smooth maximum",
        TOLMAN
    ),
    geo!(
        "solid_cone_angle",
        Class::Sterics,
        &[Arg::Atom, Arg::Atoms],
        Unit::Angle,
        SMOOTH,
        CV,
        SOLID_PARAMS,
        "cone angle of the solid angle of the shadow of the ligand (smooth edges)",
        SOLID
    ),
    geo!(
        "shielding_g",
        Class::Sterics,
        &[Arg::Atom, Arg::Atoms],
        Unit::Percent,
        SMOOTH,
        CV,
        SOLID_PARAMS,
        "G parameter: percentage of the sphere around the metal shielded by the ligand",
        SOLID
    ),
    geo!(
        "buried_volume",
        Class::Sterics,
        &[Arg::Atom, Arg::Atoms],
        Unit::Percent,
        SMOOTH,
        CV,
        VBUR_PARAMS,
        "percent buried volume of the sphere around the metal (smooth occupancy)",
        VBUR
    ),
    geo!(
        "sterimol_l",
        Class::Sterics,
        &[Arg::Atom, Arg::Atom, Arg::Atoms],
        Unit::Length,
        SMOOTH,
        CV,
        STERIMOL_PARAMS,
        "Sterimol L of the substituent (third input) bonded through its atom B (second) to the \
         atom A (first)",
        STERIMOL
    ),
    geo!(
        "sterimol_b1",
        Class::Sterics,
        &[Arg::Atom, Arg::Atom, Arg::Atoms],
        Unit::Length,
        "smooth except where an atom other than B lies on the axis",
        CV,
        STERIMOL_PARAMS,
        "Sterimol B1 (smallest width)",
        STERIMOL
    ),
    geo!(
        "sterimol_b5",
        Class::Sterics,
        &[Arg::Atom, Arg::Atom, Arg::Atoms],
        Unit::Length,
        "smooth except where an atom other than B lies on the axis",
        CV,
        STERIMOL_PARAMS,
        "Sterimol B5 (largest width)",
        STERIMOL
    ),
    elec!(
        "mulliken_charge",
        Class::Charges,
        &[Arg::Atom],
        SCALAR,
        Unit::Charge,
        "Mulliken charge",
        MULLIKEN
    ),
    elec!(
        "loewdin_charge",
        Class::Charges,
        &[Arg::Atom],
        SCALAR,
        Unit::Charge,
        "Loewdin charge",
        LOEWDIN
    ),
    elec!(
        "mulliken_spin",
        Class::Charges,
        &[Arg::Atom],
        SCALAR,
        Unit::Charge,
        "Mulliken spin population (alpha - beta)",
        MULLIKEN
    ),
    elec!(
        "loewdin_spin",
        Class::Charges,
        &[Arg::Atom],
        SCALAR,
        Unit::Charge,
        "Loewdin spin population (alpha - beta)",
        LOEWDIN
    ),
    elec!(
        "mayer_bond_order",
        Class::Delocalization,
        &[Arg::Atom, Arg::Atom],
        SCALAR,
        Unit::Number,
        "Mayer bond order",
        "I. Mayer, Chem. Phys. Lett. 1983, 97, 270 (10.1016/0009-2614(83)80005-0)"
    ),
    elec!(
        "wiberg_bond_order",
        Class::Delocalization,
        &[Arg::Atom, Arg::Atom],
        SCALAR,
        Unit::Number,
        "Wiberg bond order in the Loewdin basis",
        "K. B. Wiberg, Tetrahedron 1968, 24, 1083 (10.1016/0040-4020(68)88057-3)"
    ),
    elec!(
        "delocalization_index",
        Class::Delocalization,
        &[Arg::Atom, Arg::Atom],
        SCALAR,
        Unit::Number,
        "delocalization index from the atomic overlap matrices of Loewdin atoms",
        DI
    ),
    elec!(
        "ring_index",
        Class::RingElectronic,
        RING,
        SCALAR,
        Unit::Number,
        "Giambiagi multicentre index I_ring of the ring in its order",
        "M. Giambiagi, M. S. de Giambiagi, C. D. dos Santos Silva, A. P. de Figueiredo, \
         Phys. Chem. Chem. Phys. 2000, 2, 3381 (10.1039/B002009P)"
    ),
    elec!(
        "mci",
        Class::RingElectronic,
        RING,
        SCALAR,
        Unit::Number,
        "multicentre index: I_ring summed over all orders of the ring atoms",
        "P. Bultinck, R. Ponec, S. Van Damme, J. Phys. Org. Chem. 2005, 18, 706 \
         (10.1002/poc.922)"
    ),
    elec!(
        "pdi",
        Class::RingElectronic,
        RING,
        SCALAR,
        Unit::Number,
        "para-delocalization index of a six-membered ring",
        "J. Poater, X. Fradera, M. Duran, M. Sola, Chem. Eur. J. 2003, 9, 400 \
         (10.1002/chem.200390041)"
    ),
    elec!(
        "flu",
        Class::RingElectronic,
        RING,
        SCALAR,
        Unit::Number,
        "aromatic fluctuation index (needs reference delocalization indices)",
        "E. Matito, M. Duran, M. Sola, J. Chem. Phys. 2005, 122, 014109 (10.1063/1.1824895)"
    ),
    elec!(
        "av1245",
        Class::RingElectronic,
        RING,
        SCALAR,
        Unit::Number,
        "AV1245: 1000 times the mean of the four-centre MCI / 3 of the atoms 1, 2, 4, 5 along \
         the ring (rings of six or more)",
        "E. Matito, Phys. Chem. Chem. Phys. 2016, 18, 11839 (10.1039/C6CP00636A)"
    ),
    elec!(
        "avmin",
        Class::RingElectronic,
        RING,
        SCALAR,
        Unit::Number,
        "AVmin: 1000 times the smallest absolute four-centre MCI / 3 of the atoms 1, 2, 4, 5 \
         along the ring (rings of six or more)",
        "I. Casademont-Reig, T. Woller, J. Contreras-Garcia, M. Alonso, M. Torrent-Sucarrat, \
         E. Matito, Phys. Chem. Chem. Phys. 2018, 20, 2787 (10.1039/C7CP07581B)"
    ),
    elec!(
        "dipole",
        Class::Moments,
        &[],
        &["x", "y", "z", "total"],
        Unit::Dipole,
        "dipole moment (about the centre of nuclear charge where it matters)",
        "the density and the dipole integrals, or point charges"
    ),
    elec!(
        "quadrupole",
        Class::Moments,
        &[],
        &["xx", "yy", "zz", "xy", "xz", "yz"],
        Unit::Quadrupole,
        "traceless quadrupole moment (Buckingham) about the centre of nuclear charge",
        "A. D. Buckingham, Q. Rev. Chem. Soc. 1959, 13, 183 (10.1039/QR9591300183)"
    ),
    elec!(
        "esp_nucleus",
        Class::Moments,
        &[Arg::Atom],
        SCALAR,
        Unit::Potential,
        "electrostatic potential at the nucleus (without its own charge)",
        "P. Politzer, R. G. Parr, J. Chem. Phys. 1974, 61, 4258 (10.1063/1.1681726)"
    ),
    elec!(
        "homo",
        Class::Conceptual,
        &[],
        SCALAR,
        Unit::Energy,
        "highest occupied orbital energy",
        "the orbitals"
    ),
    elec!(
        "lumo",
        Class::Conceptual,
        &[],
        SCALAR,
        Unit::Energy,
        "lowest unoccupied orbital energy",
        "the orbitals"
    ),
    elec!(
        "hardness",
        Class::Conceptual,
        &[],
        SCALAR,
        Unit::Energy,
        "hardness IP - EA (vertical, N+1 and N-1 single points)",
        PARR
    ),
    elec!(
        "chemical_potential",
        Class::Conceptual,
        &[],
        SCALAR,
        Unit::Energy,
        "chemical potential -(IP + EA)/2",
        PARR
    ),
    elec!(
        "electrophilicity",
        Class::Conceptual,
        &[],
        SCALAR,
        Unit::Energy,
        "electrophilicity mu^2/(2 eta)",
        "R. G. Parr, L. v. Szentpaly, S. Liu, J. Am. Chem. Soc. 1999, 121, 1922 \
         (10.1021/ja983494x)"
    ),
    elec!(
        "fukui_plus",
        Class::Conceptual,
        &[Arg::Atom],
        SCALAR,
        Unit::Charge,
        "condensed Fukui function f+ (Mulliken populations)",
        FUKUI
    ),
    elec!(
        "fukui_minus",
        Class::Conceptual,
        &[Arg::Atom],
        SCALAR,
        Unit::Charge,
        "condensed Fukui function f-",
        FUKUI
    ),
    elec!(
        "dual_descriptor",
        Class::Conceptual,
        &[Arg::Atom],
        SCALAR,
        Unit::Charge,
        "dual descriptor f+ - f-",
        "C. Morell, A. Grand, A. Toro-Labbe, J. Phys. Chem. A 2005, 109, 205 \
         (10.1021/jp046577a)"
    ),
];

/// `a` followed by `b` as an array of `N = a.len() + b.len()` descriptors.
const fn join<const N: usize>(a: &[Descriptor], b: &[Descriptor]) -> [Descriptor; N] {
    let mut out = [a[0]; N];
    let mut i = 0;
    while i < a.len() {
        out[i] = a[i];
        i += 1;
    }
    let mut j = 0;
    while j < b.len() {
        out[a.len() + j] = b[j];
        j += 1;
    }
    out
}

const COUNT: usize = BASE.len() + crate::registry_molecular::MOLECULAR.len();
static JOINED: [Descriptor; COUNT] = join::<COUNT>(BASE, crate::registry_molecular::MOLECULAR);

/// Every descriptor.
pub static REGISTRY: &[Descriptor] = &JOINED;

/// The descriptor called `name`.
pub fn find(name: &str) -> Option<&'static Descriptor> {
    REGISTRY.iter().find(|d| d.name == name)
}

/// The descriptors computed by [`crate::eval::evaluate`] from positions (geometric, steric,
/// shape, radial).
pub fn geometric() -> impl Iterator<Item = &'static Descriptor> {
    REGISTRY
        .iter()
        .filter(|d| !d.class.electronic() && !d.class.graph())
}

/// The inputs of `d` as text: `ring, atom, atoms`.
pub fn inputs_text(d: &Descriptor) -> String {
    if d.args.is_empty() {
        return "molecule".to_string();
    }
    d.args
        .iter()
        .map(|a| a.label())
        .collect::<Vec<_>>()
        .join(", ")
}

/// The registry as a Markdown table (for the documentation and the listing of
/// `run_descriptors`).
pub fn table_markdown() -> String {
    let mut out = String::from(
        "| name | class | inputs | unit | differentiable | derivatives | uses | parameters | \
         what | source |\n|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for d in REGISTRY {
        let (unit, _) = d.unit.shown();
        let unit = if d.components.len() > 1 {
            format!("{unit} ({})", d.components.join(", "))
        } else {
            unit.to_string()
        };
        let params = d
            .params
            .iter()
            .map(|p| format!("{}={}", p.name, trim(p.default)))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            d.name,
            d.class.label(),
            inputs_text(d),
            if unit.is_empty() { "-" } else { &unit },
            d.smoothness,
            d.derivatives.label(),
            d.uses
                .iter()
                .map(|u| u.label())
                .collect::<Vec<_>>()
                .join(", "),
            if params.is_empty() { "-" } else { &params },
            d.summary,
            d.source
        ));
    }
    out
}

/// A number without trailing digits beyond six.
fn trim(v: f64) -> String {
    let s = format!("{v:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_registry_is_consistent() {
        let mut names: Vec<&str> = REGISTRY.iter().map(|d| d.name).collect();
        names.sort_unstable();
        let n = names.len();
        names.dedup();
        assert_eq!(names.len(), n, "a name twice");
        for d in REGISTRY {
            assert!(
                !d.components.is_empty() && !d.source.is_empty(),
                "{}",
                d.name
            );
            assert_eq!(
                d.class.electronic(),
                d.derivatives == Derivatives::FiniteDifferences,
                "{}",
                d.name
            );
            assert_eq!(
                d.class.graph(),
                d.derivatives == Derivatives::None,
                "{}",
                d.name
            );
            assert!(
                d.name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
                "{}",
                d.name
            );
        }
        assert!(geometric().count() >= 40);
        let t = table_markdown();
        assert_eq!(t.lines().count(), REGISTRY.len() + 2);
        assert!(t.contains("| `homa` | aromaticity | ring |"));
        let cone = find("cone_angle").map(|d| d.parameters(&[("beta".into(), 50.0)]));
        assert_eq!(cone, Some(vec![50.0]));
        assert_eq!(trim(1.17), "1.17");
    }
}
