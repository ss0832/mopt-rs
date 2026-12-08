//! The registry entries of the descriptors of the molecule as a whole: constitutional and
//! topological descriptors, autocorrelations and BCUT of the molecular graph
//! ([`crate::graph_eval`]); the size and shape of the molecule and the 3D-MoRSE and RDF codes
//! ([`crate::eval::evaluate`], exact derivatives); and electronic ones from the charges, Fukui
//! functions and orbital energies of a calculation (autocorrelations, BCUT and MoRSE codes of
//! charges, charged partial surface areas, charge statistics, reactivity). Each vector entry
//! counts one descriptor per component (lag, order, scattering parameter, radius).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::registry::{
    Arg, Class, Derivatives, Descriptor, Param, Unit, BETA_LENGTH, CV, FEATURE, NONE, SCALAR,
    SMOOTH,
};

const GRAPH: &str = "piecewise constant (bond graph)";
const ELECTRONIC: &str = "smooth where the electronic state does not change character";
const ATOMS: &[Arg] = &[Arg::Atoms];
const MOLECULE: &[Arg] = &[];

/// The components of the counts by element.
pub const ELEMENT_COMPONENTS: &[&str] = &[
    "H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I",
];
const BOND_ORDERS: &[&str] = &["single", "double", "triple", "aromatic"];
const RING_SIZES: &[&str] = &["3", "4", "5", "6", "7", "8", "9", "10", "11", "12+"];
const CHI: &[&str] = &["0", "1", "2", "3p", "4p", "3c", "4c", "4pc"];
const ORDERS3: &[&str] = &["1", "2", "3"];
const PATHS: &[&str] = &["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"];
const INFO: &[&str] = &["0", "1", "2", "3", "4", "5"];
const LAG0: &[&str] = &["0", "1", "2", "3", "4", "5", "6", "7", "8"];
const LAG1: &[&str] = &["1", "2", "3", "4", "5", "6", "7", "8"];
const HIGH_LOW: &[&str] = &["high", "low"];
const MORSE_S: &[&str] = &[
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
    "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
];
const RDF_R: &[&str] = &[
    "1.0", "1.5", "2.0", "2.5", "3.0", "3.5", "4.0", "4.5", "5.0", "5.5", "6.0", "6.5", "7.0",
    "7.5", "8.0", "8.5", "9.0", "9.5", "10.0", "10.5", "11.0", "11.5", "12.0", "12.5", "13.0",
    "13.5", "14.0", "14.5", "15.0", "15.5",
];
const CHARGE_STATS: &[&str] = &[
    "max",
    "min",
    "positive",
    "negative",
    "absolute",
    "mean_absolute",
    "polarity",
];
const PMI: &[&str] = &["1", "2", "3"];

const PROPERTIES: &str = "properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 \
                          (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); \
                          Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 \
                          (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. \
                          (10.1021/jp8111556) radii";
const GRAPH_COUNT: &str = "counts of the bond graph";
const CHEM: &str = "the counts of mopt-chem (mopt_chem::descriptors)";
const LOVERING: &str =
    "F. Lovering, J. Bikker, C. Humblet, J. Med. Chem. 2009, 52, 6752 (10.1021/jm901241e)";
const WIENER: &str = "H. Wiener, J. Am. Chem. Soc. 1947, 69, 17 (10.1021/ja01193a005)";
const BALABAN: &str =
    "A. T. Balaban, Chem. Phys. Lett. 1982, 89, 399 (10.1016/0009-2614(82)80009-2)";
const HARARY: &str = "D. Plavsic, S. Nikolic, N. Trinajstic, Z. Mihalic, J. Math. Chem. 1993, \
                      12, 235 (10.1007/BF01164638)";
const ZAGREB1: &str =
    "I. Gutman, N. Trinajstic, Chem. Phys. Lett. 1972, 17, 535 (10.1016/0009-2614(72)85099-1)";
const ZAGREB2: &str = "I. Gutman, B. Ruscic, N. Trinajstic, C. F. Wilcox, J. Chem. Phys. 1975, \
                       62, 3399 (10.1063/1.430994)";
const CHI_SRC: &str = "M. Randic, J. Am. Chem. Soc. 1975, 97, 6609 (10.1021/ja00856a001); \
                       L. B. Kier, L. H. Hall, W. J. Murray, M. Randic, J. Pharm. Sci. 1975, 64, \
                       1971 (10.1002/jps.2600641214)";
const CHI_V: &str = "L. B. Kier, L. H. Hall, J. Pharm. Sci. 1981, 70, 583 \
                     (10.1002/jps.2600700602); 1983, 72, 1170 (10.1002/jps.2600721016)";
const KAPPA: &str = "L. B. Kier, Quant. Struct.-Act. Relat. 1985, 4, 109 \
                     (10.1002/qsar.19850040303); 1986, 5, 1 (10.1002/qsar.19860050102)";
const KAPPA_A: &str = "L. B. Kier, Quant. Struct.-Act. Relat. 1986, 5, 7 \
                       (10.1002/qsar.19860050103); L. H. Hall, L. B. Kier, Rev. Comput. Chem. \
                       1991, 2, 367 (10.1002/9780470125793.ch9); radii as a reprint gives them";
const PHI: &str = "L. B. Kier, Quant. Struct.-Act. Relat. 1989, 8, 221 (10.1002/qsar.19890080307)";
const PETITJEAN: &str =
    "M. Petitjean, J. Chem. Inf. Comput. Sci. 1992, 32, 331 (10.1021/ci00008a012)";
const SHARMA: &str = "V. Sharma, R. Goswami, A. K. Madan, J. Chem. Inf. Comput. Sci. 1997, 37, \
                      273 (10.1021/ci960049h)";
const SCHULTZ: &str =
    "H. P. Schultz, J. Chem. Inf. Comput. Sci. 1989, 29, 227 (10.1021/ci00063a012)";
const HOSOYA: &str = "H. Hosoya, Bull. Chem. Soc. Jpn. 1971, 44, 2332 (10.1246/bcsj.44.2332)";
const KIRCHHOFF: &str = "D. J. Klein, M. Randic, J. Math. Chem. 1993, 12, 81 \
                         (10.1007/BF01164627); I. Gutman, B. Mohar, J. Chem. Inf. Comput. Sci. \
                         1996, 36, 982 (10.1021/ci960007t)";
const ESTRADA: &str =
    "E. Estrada, Chem. Phys. Lett. 2000, 319, 713 (10.1016/S0009-2614(00)00158-5)";
const RUECKER: &str = "G. Ruecker, C. Ruecker, J. Chem. Inf. Comput. Sci. 1993, 33, 683 \
                       (10.1021/ci00015a005)";
const BASAK: &str = "S. C. Basak, A. B. Roy, J. J. Ghosh, Proc. 2nd Int. Conf. Math. Model. \
                     1979, 2, 851; V. R. Magnuson, D. K. Harriss, S. C. Basak, Stud. Phys. Theor. \
                     Chem. 1983, 28, 178";
const MOREAU: &str = "G. Moreau, P. Broto, Nouv. J. Chim. 1980, 4, 359; 757";
const MORAN: &str = "P. A. P. Moran, Biometrika 1950, 37, 17 (10.1093/biomet/37.1-2.17)";
const GEARY: &str = "R. C. Geary, The Incorporated Statistician 1954, 5, 115 (10.2307/2986645)";
const BURDEN: &str = "F. R. Burden, J. Chem. Inf. Comput. Sci. 1989, 29, 225 \
                      (10.1021/ci00063a011); R. S. Pearlman, K. M. Smith, Perspect. Drug \
                      Discov. Des. 1998, 9-11, 339 (10.1023/A:1027232610247)";
const INERTIA: &str = "principal moments of the inertia tensor";
const SAUER: &str = "W. H. B. Sauer, M. K. Schwarz, J. Chem. Inf. Comput. Sci. 2003, 43, 987 \
                     (10.1021/ci025599w)";
const RUDNICK: &str = "J. A. Aronovitz, D. R. Nelson, J. Physique 1986, 47, 1445; \
                       J. Rudnick, G. Gaspari, J. Phys. A 1986, 19, L191 \
                       (10.1088/0305-4470/19/4/004); D. N. Theodorou, U. W. Suter, \
                       Macromolecules 1985, 18, 1206 (10.1021/ma00148a028)";
const TODESCHINI: &str = "R. Todeschini, V. Consonni, Handbook of Molecular Descriptors \
                          (Wiley-VCH, 2000) (10.1002/9783527613106); to verify";
const KATRITZKY: &str = "A. R. Katritzky, L. Mu, V. S. Lobanov, M. Karelson, J. Phys. Chem. \
                         1996, 100, 10400 (10.1021/jp953224q)";
const KATRITZKY_ALL: &str = "the all-pairs variant of the gravitational index of A. R. \
                             Katritzky et al., J. Phys. Chem. 1996, 100, 10400 \
                             (10.1021/jp953224q); its source to verify";
const GEOMETRIC: &str = "the geometric eccentricities, as the topological radius and diameter \
                         in three dimensions; Petitjean's coefficient (J. Chem. Inf. Comput. \
                         Sci. 1992, 32, 331, 10.1021/ci00008a012; not read) may use the \
                         smallest enclosing sphere instead";
const MORSE: &str = "J. H. Schuur, P. Selzer, J. Gasteiger, J. Chem. Inf. Comput. Sci. 1996, 36, \
                     334 (10.1021/ci950164c)";
const RDF: &str = "M. C. Hemmer, V. Steinhauer, J. Gasteiger, Vib. Spectrosc. 1999, 19, 151 \
                   (10.1016/S0924-2031(99)00014-4); grid and B of this crate";
const CPSA: &str = "D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); \
                    PPSA-2, RPCS, WPSA as secondary sources state them, to verify";
const KARELSON: &str = "M. Karelson, V. S. Lobanov, A. R. Katritzky, Chem. Rev. 1996, 96, 1027 \
                        (10.1021/cr950202r)";
const KOOPMANS: &str = "T. Koopmans, Physica 1934, 1, 104 (10.1016/S0031-8914(34)90011-2); \
                        R. G. Parr, R. G. Pearson, J. Am. Chem. Soc. 1983, 105, 7512 \
                        (10.1021/ja00364a005)";
const YANG: &str =
    "W. Yang, W. J. Mortier, J. Am. Chem. Soc. 1986, 108, 5708 (10.1021/ja00279a008)";
const PARR99: &str = "R. G. Parr, L. v. Szentpaly, S. Liu, J. Am. Chem. Soc. 1999, 121, 1922 \
                      (10.1021/ja983494x)";
const GAZQUEZ: &str = "J. L. Gazquez, A. Cedillo, A. Vela, J. Phys. Chem. A 2007, 111, 1966 \
                       (10.1021/jp065459f)";
const AYERS: &str = "P. W. Ayers, J. S. M. Anderson, L. J. Bartolotti, Int. J. Quantum Chem. \
                     2005, 101, 520 (10.1002/qua.20307)";
const CHATTARAJ: &str = "P. K. Chattaraj, B. Maiti, U. Sarkar, J. Phys. Chem. A 2003, 107, 4973 \
                         (10.1021/jp034707u)";

const RDF_PARAMS: &[Param] = &[Param {
    name: "b",
    // 100 per Angstrom^2 in per Bohr^2.
    default: 100.0 * 0.529_177_210_903 * 0.529_177_210_903,
    meaning: "smoothing parameter B of the RDF code (1/bohr^2; 100 1/angstrom^2)",
}];

macro_rules! graph {
    ($name:expr, $class:expr, $components:expr, $unit:expr, $summary:expr, $source:expr) => {
        Descriptor {
            name: $name,
            class: $class,
            args: MOLECULE,
            components: $components,
            unit: $unit,
            smoothness: GRAPH,
            derivatives: Derivatives::None,
            uses: FEATURE,
            params: NONE,
            summary: $summary,
            source: $source,
        }
    };
}

macro_rules! spatial {
    ($name:expr, $class:expr, $args:expr, $components:expr, $unit:expr, $smooth:expr,
     $uses:expr, $params:expr, $summary:expr, $source:expr) => {
        Descriptor {
            name: $name,
            class: $class,
            args: $args,
            components: $components,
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

macro_rules! electronic {
    ($name:expr, $class:expr, $args:expr, $components:expr, $unit:expr, $summary:expr,
     $source:expr) => {
        Descriptor {
            name: $name,
            class: $class,
            args: $args,
            components: $components,
            unit: $unit,
            smoothness: ELECTRONIC,
            derivatives: Derivatives::FiniteDifferences,
            uses: FEATURE,
            params: NONE,
            summary: $summary,
            source: $source,
        }
    };
}

use Class::{
    Autocorrelation as Ac, Bcut, ChargeStatistics as Cs, Constitutional as Con, Cpsa as Cp,
    ElectronicAutocorrelation as Eac, ElectronicBcut as Eb, ElectronicMorse as Em, Morse as Mo,
    Rdf as Rd, Reactivity as Re, Shape as Sh, Topological as Top,
};

/// The descriptors of the molecule as a whole.
pub const MOLECULAR: &[Descriptor] = &[
    // Constitutional.
    graph!(
        "atom_count",
        Con,
        SCALAR,
        Unit::Number,
        "atoms, hydrogens included",
        GRAPH_COUNT
    ),
    graph!(
        "element_counts",
        Con,
        ELEMENT_COMPONENTS,
        Unit::Number,
        "atoms of H, B, C, N, O, F, Si, P, S, Cl, Br, I",
        GRAPH_COUNT
    ),
    graph!(
        "heteroatom_count",
        Con,
        SCALAR,
        Unit::Number,
        "atoms other than C and H",
        GRAPH_COUNT
    ),
    graph!(
        "halogen_count",
        Con,
        SCALAR,
        Unit::Number,
        "atoms of F, Cl, Br, I, At",
        GRAPH_COUNT
    ),
    graph!(
        "bond_count",
        Con,
        SCALAR,
        Unit::Number,
        "bonds of the hydrogen-filled graph",
        GRAPH_COUNT
    ),
    graph!(
        "bond_order_counts",
        Con,
        BOND_ORDERS,
        Unit::Number,
        "single (bonds to H included), double, triple and aromatic bonds",
        GRAPH_COUNT
    ),
    graph!(
        "ring_size_counts",
        Con,
        RING_SIZES,
        Unit::Number,
        "rings of the smallest set of smallest rings by size",
        GRAPH_COUNT
    ),
    graph!(
        "heteroaromatic_ring_count",
        Con,
        SCALAR,
        Unit::Number,
        "rings with all bonds aromatic and an atom other than C",
        GRAPH_COUNT
    ),
    graph!(
        "stereocentre_count",
        Con,
        SCALAR,
        Unit::Number,
        "tetrahedral centres with all neighbours different (refinement of the graph)",
        "B. Weisfeiler, A. Leman 1968; H. L. Morgan, J. Chem. Doc. 1965, 5, 107 \
         (10.1021/c160017a018), the classes"
    ),
    graph!(
        "monoisotopic_mass",
        Con,
        SCALAR,
        Unit::Mass,
        "mass of the molecule of the most abundant isotopes",
        PROPERTIES
    ),
    graph!(
        "mean_atomic_mass",
        Con,
        SCALAR,
        Unit::Mass,
        "mean standard atomic weight of the atoms",
        PROPERTIES
    ),
    graph!(
        "sum_vdw_volume",
        Con,
        SCALAR,
        Unit::Volume,
        "sum of the van der Waals volumes 4/3 pi r^3 of the atoms",
        PROPERTIES
    ),
    graph!(
        "mean_vdw_volume",
        Con,
        SCALAR,
        Unit::Volume,
        "mean van der Waals volume of the atoms",
        PROPERTIES
    ),
    graph!(
        "sum_electronegativity",
        Con,
        SCALAR,
        Unit::Number,
        "sum of the Sanderson electronegativities of the atoms",
        PROPERTIES
    ),
    graph!(
        "mean_electronegativity",
        Con,
        SCALAR,
        Unit::Number,
        "mean Sanderson electronegativity of the atoms",
        PROPERTIES
    ),
    graph!(
        "sum_polarizability",
        Con,
        SCALAR,
        Unit::Volume,
        "sum of the static polarizabilities of the atoms",
        PROPERTIES
    ),
    graph!(
        "mean_polarizability",
        Con,
        SCALAR,
        Unit::Volume,
        "mean static polarizability of the atoms",
        PROPERTIES
    ),
    graph!(
        "sum_ionization_energy",
        Con,
        SCALAR,
        Unit::Energy,
        "sum of the first ionization energies of the atoms",
        PROPERTIES
    ),
    graph!(
        "mean_ionization_energy",
        Con,
        SCALAR,
        Unit::Energy,
        "mean first ionization energy of the atoms",
        PROPERTIES
    ),
    graph!(
        "heavy_atom_count",
        Con,
        SCALAR,
        Unit::Number,
        "atoms other than H (the existing count of mopt-chem)",
        CHEM
    ),
    graph!(
        "molecular_weight",
        Con,
        SCALAR,
        Unit::Mass,
        "molecular weight (the existing value of mopt-chem)",
        CHEM
    ),
    graph!(
        "ring_count",
        Con,
        SCALAR,
        Unit::Number,
        "rings of the smallest set of smallest rings (the existing count of mopt-chem)",
        CHEM
    ),
    graph!(
        "aromatic_ring_count",
        Con,
        SCALAR,
        Unit::Number,
        "aromatic rings (the existing count of mopt-chem)",
        CHEM
    ),
    graph!(
        "fraction_sp3",
        Con,
        SCALAR,
        Unit::Number,
        "fraction of the carbons that are sp3 (the existing value of mopt-chem)",
        LOVERING
    ),
    // Topological.
    graph!(
        "wiener",
        Top,
        SCALAR,
        Unit::Number,
        "Wiener index: sum of the topological distances",
        WIENER
    ),
    graph!(
        "wiener_mean",
        Top,
        SCALAR,
        Unit::Number,
        "mean topological distance",
        WIENER
    ),
    graph!(
        "balaban_j",
        Top,
        SCALAR,
        Unit::Number,
        "Balaban's distance connectivity J",
        BALABAN
    ),
    graph!(
        "harary",
        Top,
        SCALAR,
        Unit::Number,
        "Harary index: sum of the reciprocal distances",
        HARARY
    ),
    graph!(
        "zagreb_m1",
        Top,
        SCALAR,
        Unit::Number,
        "first Zagreb index: sum of the squared degrees",
        ZAGREB1
    ),
    graph!(
        "zagreb_m2",
        Top,
        SCALAR,
        Unit::Number,
        "second Zagreb index: sum over bonds of the products of degrees",
        ZAGREB2
    ),
    graph!(
        "chi",
        Top,
        CHI,
        Unit::Number,
        "connectivity indices: paths of 0-4 bonds, clusters of 3 and 4, path-cluster of 4",
        CHI_SRC
    ),
    graph!(
        "chi_valence",
        Top,
        CHI,
        Unit::Number,
        "valence connectivity indices (Kier-Hall delta_v; main-group elements)",
        CHI_V
    ),
    graph!(
        "kappa",
        Top,
        ORDERS3,
        Unit::Number,
        "Kier's shape indices of orders 1-3",
        KAPPA
    ),
    graph!(
        "kappa_alpha",
        Top,
        ORDERS3,
        Unit::Number,
        "Kier's kappa-alpha indices (covalent radii by hybridization)",
        KAPPA_A
    ),
    graph!(
        "kier_flexibility",
        Top,
        SCALAR,
        Unit::Number,
        "Kier's flexibility kappa_alpha_1 kappa_alpha_2 / n",
        PHI
    ),
    graph!(
        "topological_radius",
        Top,
        SCALAR,
        Unit::Number,
        "smallest topological eccentricity",
        PETITJEAN
    ),
    graph!(
        "topological_diameter",
        Top,
        SCALAR,
        Unit::Number,
        "largest topological eccentricity",
        PETITJEAN
    ),
    graph!(
        "petitjean_index",
        Top,
        SCALAR,
        Unit::Number,
        "Petitjean's shape index (D - R)/R",
        PETITJEAN
    ),
    graph!(
        "eccentric_connectivity",
        Top,
        SCALAR,
        Unit::Number,
        "sum of degree times eccentricity",
        SHARMA
    ),
    graph!(
        "schultz_mti",
        Top,
        SCALAR,
        Unit::Number,
        "Schultz molecular topological index",
        SCHULTZ
    ),
    graph!(
        "hosoya_z",
        Top,
        SCALAR,
        Unit::Number,
        "Hosoya's Z: sets of non-adjacent bonds, the empty set included",
        HOSOYA
    ),
    graph!(
        "kirchhoff",
        Top,
        SCALAR,
        Unit::Number,
        "Kirchhoff index: sum of the resistance distances",
        KIRCHHOFF
    ),
    graph!(
        "estrada_index",
        Top,
        SCALAR,
        Unit::Number,
        "Estrada index: sum of exp of the adjacency eigenvalues",
        ESTRADA
    ),
    graph!(
        "path_counts",
        Top,
        PATHS,
        Unit::Number,
        "simple paths of 1 to 10 bonds",
        RUECKER
    ),
    graph!(
        "total_path_count",
        Top,
        SCALAR,
        Unit::Number,
        "all simple paths of one bond or more",
        RUECKER
    ),
    graph!(
        "total_walk_count",
        Top,
        SCALAR,
        Unit::Number,
        "total walk count: molecular walk counts of 1 to n-1 bonds",
        RUECKER
    ),
    graph!(
        "information_content",
        Top,
        INFO,
        Unit::Number,
        "information content IC of the neighbourhoods of order 0-5 (hydrogen-filled graph)",
        BASAK
    ),
    graph!(
        "structural_information",
        Top,
        INFO,
        Unit::Number,
        "structural information content IC / log2 n",
        BASAK
    ),
    graph!(
        "complementary_information",
        Top,
        INFO,
        Unit::Number,
        "complementary information content log2 n - IC",
        BASAK
    ),
    graph!(
        "bonding_information",
        Top,
        INFO,
        Unit::Number,
        "bonding information content IC / log2 q (q: sum of the bond orders)",
        BASAK
    ),
    // Autocorrelations.
    graph!(
        "ats_mass",
        Ac,
        LAG0,
        Unit::Custom("u^2"),
        "Moreau-Broto autocorrelation of the atomic masses, lags 0-8",
        MOREAU
    ),
    graph!(
        "ats_volume",
        Ac,
        LAG0,
        Unit::Custom("angstrom^6"),
        "Moreau-Broto autocorrelation of the van der Waals volumes",
        MOREAU
    ),
    graph!(
        "ats_electronegativity",
        Ac,
        LAG0,
        Unit::Number,
        "Moreau-Broto autocorrelation of the Sanderson electronegativities",
        MOREAU
    ),
    graph!(
        "ats_polarizability",
        Ac,
        LAG0,
        Unit::Custom("angstrom^6"),
        "Moreau-Broto autocorrelation of the polarizabilities",
        MOREAU
    ),
    graph!(
        "moran_mass",
        Ac,
        LAG1,
        Unit::Number,
        "Moran's coefficient of the atomic masses, lags 1-8",
        MORAN
    ),
    graph!(
        "moran_volume",
        Ac,
        LAG1,
        Unit::Number,
        "Moran's coefficient of the van der Waals volumes",
        MORAN
    ),
    graph!(
        "moran_electronegativity",
        Ac,
        LAG1,
        Unit::Number,
        "Moran's coefficient of the Sanderson electronegativities",
        MORAN
    ),
    graph!(
        "moran_polarizability",
        Ac,
        LAG1,
        Unit::Number,
        "Moran's coefficient of the polarizabilities",
        MORAN
    ),
    graph!(
        "geary_mass",
        Ac,
        LAG1,
        Unit::Number,
        "Geary's coefficient of the atomic masses, lags 1-8",
        GEARY
    ),
    graph!(
        "geary_volume",
        Ac,
        LAG1,
        Unit::Number,
        "Geary's coefficient of the van der Waals volumes",
        GEARY
    ),
    graph!(
        "geary_electronegativity",
        Ac,
        LAG1,
        Unit::Number,
        "Geary's coefficient of the Sanderson electronegativities",
        GEARY
    ),
    graph!(
        "geary_polarizability",
        Ac,
        LAG1,
        Unit::Number,
        "Geary's coefficient of the polarizabilities",
        GEARY
    ),
    // BCUT.
    graph!(
        "bcut_mass",
        Bcut,
        HIGH_LOW,
        Unit::Custom("u"),
        "highest and lowest eigenvalues of the Burden matrix with the atomic masses",
        BURDEN
    ),
    graph!(
        "bcut_volume",
        Bcut,
        HIGH_LOW,
        Unit::Custom("angstrom^3"),
        "BCUT with the van der Waals volumes",
        BURDEN
    ),
    graph!(
        "bcut_electronegativity",
        Bcut,
        HIGH_LOW,
        Unit::Number,
        "BCUT with the Sanderson electronegativities",
        BURDEN
    ),
    graph!(
        "bcut_polarizability",
        Bcut,
        HIGH_LOW,
        Unit::Custom("angstrom^3"),
        "BCUT with the polarizabilities",
        BURDEN
    ),
    // Shape.
    spatial!(
        "radius_of_gyration",
        Sh,
        ATOMS,
        SCALAR,
        Unit::Length,
        SMOOTH,
        CV,
        NONE,
        "mass-weighted radius of gyration",
        RUDNICK
    ),
    spatial!(
        "principal_moments",
        Sh,
        ATOMS,
        PMI,
        Unit::Inertia,
        "not where two moments are equal",
        FEATURE,
        NONE,
        "principal moments of inertia, ascending",
        INERTIA
    ),
    spatial!(
        "npr1",
        Sh,
        ATOMS,
        SCALAR,
        Unit::Number,
        "not where I2 = I3 or at a single point",
        CV,
        NONE,
        "normalized principal moment ratio I1/I3",
        SAUER
    ),
    spatial!(
        "npr2",
        Sh,
        ATOMS,
        SCALAR,
        Unit::Number,
        "not where two moments are equal",
        CV,
        NONE,
        "normalized principal moment ratio I2/I3",
        SAUER
    ),
    spatial!(
        "asphericity",
        Sh,
        ATOMS,
        SCALAR,
        Unit::Number,
        SMOOTH,
        CV,
        NONE,
        "asphericity of the mass-weighted gyration tensor (0 sphere, 1/4 disc, 1 rod)",
        RUDNICK
    ),
    spatial!(
        "eccentricity",
        Sh,
        ATOMS,
        SCALAR,
        Unit::Number,
        "not where I1 or I3 is degenerate",
        FEATURE,
        NONE,
        "eccentricity sqrt(I3^2 - I1^2)/I3",
        TODESCHINI
    ),
    spatial!(
        "spherocity",
        Sh,
        ATOMS,
        SCALAR,
        Unit::Number,
        "not where the smallest eigenvalue is degenerate",
        FEATURE,
        NONE,
        "spherocity 3 l1/(l1 + l2 + l3) of the unweighted gyration tensor",
        TODESCHINI
    ),
    spatial!(
        "inertial_shape_factor",
        Sh,
        ATOMS,
        SCALAR,
        Unit::InverseInertia,
        "not where two moments are equal; none for linear molecules",
        FEATURE,
        NONE,
        "inertial shape factor I2/(I1 I3)",
        TODESCHINI
    ),
    spatial!(
        "gravitational_index",
        Sh,
        ATOMS,
        SCALAR,
        Unit::Gravitation,
        SMOOTH,
        FEATURE,
        NONE,
        "gravitational index over all pairs of atoms",
        KATRITZKY_ALL
    ),
    spatial!(
        "gravitational_bonds",
        Sh,
        &[Arg::Pairs],
        SCALAR,
        Unit::Gravitation,
        SMOOTH,
        FEATURE,
        NONE,
        "gravitational index over the bonded pairs",
        KATRITZKY
    ),
    spatial!(
        "geometric_radius",
        Sh,
        ATOMS,
        SCALAR,
        Unit::Length,
        SMOOTH,
        FEATURE,
        BETA_LENGTH,
        "geometric radius: smallest geometric eccentricity (smooth extrema)",
        GEOMETRIC
    ),
    spatial!(
        "geometric_diameter",
        Sh,
        ATOMS,
        SCALAR,
        Unit::Length,
        SMOOTH,
        FEATURE,
        BETA_LENGTH,
        "geometric diameter: largest interatomic distance (smooth maximum)",
        GEOMETRIC
    ),
    spatial!(
        "geometric_shape_index",
        Sh,
        ATOMS,
        SCALAR,
        Unit::Number,
        SMOOTH,
        FEATURE,
        BETA_LENGTH,
        "geometric shape coefficient (D - R)/R",
        GEOMETRIC
    ),
    // Radial codes.
    spatial!(
        "morse",
        Mo,
        ATOMS,
        MORSE_S,
        Unit::Number,
        SMOOTH,
        FEATURE,
        NONE,
        "unweighted 3D-MoRSE code at s = 0..31 per angstrom",
        MORSE
    ),
    spatial!(
        "morse_mass",
        Mo,
        ATOMS,
        MORSE_S,
        Unit::Custom("u^2"),
        SMOOTH,
        FEATURE,
        NONE,
        "3D-MoRSE code weighted by the atomic masses",
        MORSE
    ),
    spatial!(
        "rdf",
        Rd,
        ATOMS,
        RDF_R,
        Unit::Number,
        SMOOTH,
        FEATURE,
        RDF_PARAMS,
        "unweighted radial distribution function code at R = 1.0..15.5 angstrom",
        RDF
    ),
    // Electronic: autocorrelations.
    electronic!(
        "ats_mulliken",
        Eac,
        MOLECULE,
        LAG0,
        Unit::Custom("e^2"),
        "Moreau-Broto autocorrelation of the Mulliken charges, lags 0-8",
        MOREAU
    ),
    electronic!(
        "ats_loewdin",
        Eac,
        MOLECULE,
        LAG0,
        Unit::Custom("e^2"),
        "Moreau-Broto autocorrelation of the Loewdin charges",
        MOREAU
    ),
    electronic!(
        "ats_fukui_plus",
        Eac,
        MOLECULE,
        LAG0,
        Unit::Custom("e^2"),
        "Moreau-Broto autocorrelation of the condensed Fukui functions f+ (needs the ions; \
         not differentiated)",
        MOREAU
    ),
    electronic!(
        "ats_fukui_minus",
        Eac,
        MOLECULE,
        LAG0,
        Unit::Custom("e^2"),
        "Moreau-Broto autocorrelation of the condensed Fukui functions f- (needs the ions; \
         not differentiated)",
        MOREAU
    ),
    electronic!(
        "moran_mulliken",
        Eac,
        MOLECULE,
        LAG1,
        Unit::Number,
        "Moran's coefficient of the Mulliken charges, lags 1-8",
        MORAN
    ),
    electronic!(
        "moran_loewdin",
        Eac,
        MOLECULE,
        LAG1,
        Unit::Number,
        "Moran's coefficient of the Loewdin charges",
        MORAN
    ),
    electronic!(
        "moran_fukui_plus",
        Eac,
        MOLECULE,
        LAG1,
        Unit::Number,
        "Moran's coefficient of f+ (not differentiated)",
        MORAN
    ),
    electronic!(
        "moran_fukui_minus",
        Eac,
        MOLECULE,
        LAG1,
        Unit::Number,
        "Moran's coefficient of f- (not differentiated)",
        MORAN
    ),
    electronic!(
        "geary_mulliken",
        Eac,
        MOLECULE,
        LAG1,
        Unit::Number,
        "Geary's coefficient of the Mulliken charges, lags 1-8",
        GEARY
    ),
    electronic!(
        "geary_loewdin",
        Eac,
        MOLECULE,
        LAG1,
        Unit::Number,
        "Geary's coefficient of the Loewdin charges",
        GEARY
    ),
    electronic!(
        "geary_fukui_plus",
        Eac,
        MOLECULE,
        LAG1,
        Unit::Number,
        "Geary's coefficient of f+ (not differentiated)",
        GEARY
    ),
    electronic!(
        "geary_fukui_minus",
        Eac,
        MOLECULE,
        LAG1,
        Unit::Number,
        "Geary's coefficient of f- (not differentiated)",
        GEARY
    ),
    // Electronic: BCUT.
    electronic!(
        "bcut_mulliken",
        Eb,
        MOLECULE,
        HIGH_LOW,
        Unit::Charge,
        "BCUT with the Mulliken charges of the heavy atoms (their hydrogens' added)",
        BURDEN
    ),
    electronic!(
        "bcut_loewdin",
        Eb,
        MOLECULE,
        HIGH_LOW,
        Unit::Charge,
        "BCUT with the Loewdin charges of the heavy atoms (their hydrogens' added)",
        BURDEN
    ),
    electronic!(
        "bcut_fukui_plus",
        Eb,
        MOLECULE,
        HIGH_LOW,
        Unit::Charge,
        "BCUT with f+ of the heavy atoms (their hydrogens' added; not differentiated)",
        BURDEN
    ),
    electronic!(
        "bcut_fukui_minus",
        Eb,
        MOLECULE,
        HIGH_LOW,
        Unit::Charge,
        "BCUT with f- of the heavy atoms (their hydrogens' added; not differentiated)",
        BURDEN
    ),
    // Electronic: MoRSE.
    electronic!(
        "morse_loewdin",
        Em,
        MOLECULE,
        MORSE_S,
        Unit::Custom("e^2"),
        "3D-MoRSE code weighted by the Loewdin charges",
        MORSE
    ),
    // Electronic: charged partial surface areas.
    electronic!(
        "ppsa1",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("angstrom^2"),
        "partial positive surface area (Loewdin charges, solvent-accessible areas)",
        CPSA
    ),
    electronic!(
        "ppsa2",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("e angstrom^2"),
        "PPSA-1 times the total positive charge",
        CPSA
    ),
    electronic!(
        "ppsa3",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("e angstrom^2"),
        "charge-weighted partial positive surface area",
        CPSA
    ),
    electronic!(
        "pnsa1",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("angstrom^2"),
        "partial negative surface area",
        CPSA
    ),
    electronic!(
        "pnsa2",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("e angstrom^2"),
        "PNSA-1 times the total negative charge",
        CPSA
    ),
    electronic!(
        "pnsa3",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("e angstrom^2"),
        "charge-weighted partial negative surface area",
        CPSA
    ),
    electronic!(
        "dpsa1",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("angstrom^2"),
        "PPSA-1 - PNSA-1",
        CPSA
    ),
    electronic!(
        "dpsa2",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("e angstrom^2"),
        "PPSA-2 - PNSA-2",
        CPSA
    ),
    electronic!(
        "dpsa3",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("e angstrom^2"),
        "PPSA-3 - PNSA-3",
        CPSA
    ),
    electronic!(
        "fpsa1",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Number,
        "PPSA-1 / total area",
        CPSA
    ),
    electronic!(
        "fpsa2",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Charge,
        "PPSA-2 / total area",
        CPSA
    ),
    electronic!(
        "fpsa3",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Charge,
        "PPSA-3 / total area",
        CPSA
    ),
    electronic!(
        "fnsa1",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Number,
        "PNSA-1 / total area",
        CPSA
    ),
    electronic!(
        "fnsa2",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Charge,
        "PNSA-2 / total area",
        CPSA
    ),
    electronic!(
        "fnsa3",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Charge,
        "PNSA-3 / total area",
        CPSA
    ),
    electronic!(
        "wpsa1",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("angstrom^4"),
        "PPSA-1 times total area / 1000",
        CPSA
    ),
    electronic!(
        "wpsa2",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("e angstrom^4"),
        "PPSA-2 times total area / 1000",
        CPSA
    ),
    electronic!(
        "wpsa3",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("e angstrom^4"),
        "PPSA-3 times total area / 1000",
        CPSA
    ),
    electronic!(
        "wnsa1",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("angstrom^4"),
        "PNSA-1 times total area / 1000",
        CPSA
    ),
    electronic!(
        "wnsa2",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("e angstrom^4"),
        "PNSA-2 times total area / 1000",
        CPSA
    ),
    electronic!(
        "wnsa3",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("e angstrom^4"),
        "PNSA-3 times total area / 1000",
        CPSA
    ),
    electronic!(
        "rpcg",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Number,
        "relative positive charge: most positive charge / total positive charge",
        CPSA
    ),
    electronic!(
        "rncg",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Number,
        "relative negative charge: most negative charge / total negative charge",
        CPSA
    ),
    electronic!(
        "rpcs",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("angstrom^2"),
        "area of the most positive atom times RPCG",
        CPSA
    ),
    electronic!(
        "rncs",
        Cp,
        MOLECULE,
        SCALAR,
        Unit::Custom("angstrom^2"),
        "area of the most negative atom times RNCG",
        CPSA
    ),
    // Electronic: charge statistics.
    electronic!(
        "charge_stats_mulliken",
        Cs,
        MOLECULE,
        CHARGE_STATS,
        Unit::Charge,
        "Mulliken charges: max, min, sums of positive, negative, absolute, mean absolute, \
         polarity max - min",
        KARELSON
    ),
    electronic!(
        "charge_stats_loewdin",
        Cs,
        MOLECULE,
        CHARGE_STATS,
        Unit::Charge,
        "the same of the Loewdin charges",
        KARELSON
    ),
    // Electronic: reactivity.
    electronic!(
        "koopmans_ip",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "ionization potential -e_HOMO (Koopmans)",
        KOOPMANS
    ),
    electronic!(
        "koopmans_ea",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "electron affinity -e_LUMO (Koopmans)",
        KOOPMANS
    ),
    electronic!(
        "koopmans_hardness",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "hardness e_LUMO - e_HOMO",
        KOOPMANS
    ),
    electronic!(
        "koopmans_chemical_potential",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "chemical potential (e_HOMO + e_LUMO)/2",
        KOOPMANS
    ),
    electronic!(
        "koopmans_electrophilicity",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "electrophilicity mu^2/(2 eta) of the orbital energies",
        PARR99
    ),
    electronic!(
        "softness",
        Re,
        MOLECULE,
        SCALAR,
        Unit::InverseEnergy,
        "global softness 1/(IP - EA) (vertical; not differentiated)",
        YANG
    ),
    electronic!(
        "max_charge_transfer",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Number,
        "largest uptake of electrons -mu/eta (vertical; not differentiated)",
        PARR99
    ),
    electronic!(
        "electron_donating_power",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "omega- = (3 IP + EA)^2 / (16 (IP - EA)) (vertical; not differentiated)",
        GAZQUEZ
    ),
    electronic!(
        "electron_accepting_power",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "omega+ = (IP + 3 EA)^2 / (16 (IP - EA)) (vertical; not differentiated)",
        GAZQUEZ
    ),
    electronic!(
        "electrofugality",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "electrofugality IP + omega (vertical; not differentiated)",
        AYERS
    ),
    electronic!(
        "nucleofugality",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "nucleofugality -EA + omega (vertical; not differentiated)",
        AYERS
    ),
    electronic!(
        "homo_minus_1",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "energy of the orbital below the HOMO",
        "the orbitals"
    ),
    electronic!(
        "homo_minus_2",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "energy of the second orbital below the HOMO",
        "the orbitals"
    ),
    electronic!(
        "lumo_plus_1",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "energy of the orbital above the LUMO",
        "the orbitals"
    ),
    electronic!(
        "lumo_plus_2",
        Re,
        MOLECULE,
        SCALAR,
        Unit::Energy,
        "energy of the second orbital above the LUMO",
        "the orbitals"
    ),
    electronic!(
        "local_softness_plus",
        Re,
        &[Arg::Atom],
        SCALAR,
        Unit::InverseEnergy,
        "local softness s+ = S f+ of an atom (not differentiated)",
        YANG
    ),
    electronic!(
        "local_softness_minus",
        Re,
        &[Arg::Atom],
        SCALAR,
        Unit::InverseEnergy,
        "local softness s- = S f- of an atom (not differentiated)",
        YANG
    ),
    electronic!(
        "philicity_plus",
        Re,
        &[Arg::Atom],
        SCALAR,
        Unit::Energy,
        "local electrophilicity omega f+ of an atom (not differentiated)",
        CHATTARAJ
    ),
    electronic!(
        "philicity_minus",
        Re,
        &[Arg::Atom],
        SCALAR,
        Unit::Energy,
        "local nucleophilic philicity omega f- of an atom (not differentiated)",
        CHATTARAJ
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The count of the descriptors added here: each component one descriptor, the existing
    /// counts of mopt-chem left out.
    #[test]
    fn counts_of_the_added_descriptors() {
        let count = |electronic: bool| -> usize {
            MOLECULAR
                .iter()
                .filter(|d| d.class.electronic() == electronic && d.source != CHEM)
                .filter(|d| d.name != "fraction_sp3")
                .map(|d| d.components.len())
                .sum()
        };
        assert_eq!(count(false), 332);
        assert_eq!(count(true), 198);
    }
}
