//! Atomic properties: the weights of the constitutional sums, the autocorrelations, BCUT and
//! the weighted 3D descriptors, and the valence data of the connectivity indices.
//!
//! Each table comes from its primary compilation; an element the compilation does not give has
//! no value here (`None`), and a descriptor that needs it says so instead of guessing.
//!
//! - **Standard atomic weights** ([`atomic_weight`], u): CIAAW, T. Prohaska et al., "Standard
//!   atomic weights of the elements 2021 (IUPAC Technical Report)", Pure Appl. Chem. 2022, 94,
//!   573-600 (DOI: 10.1515/pac-2019-0603), with the revision of Zr of CIAAW 2024; the value of
//!   the table without its uncertainty, and for the elements given as an interval (H, Li, B, C,
//!   N, O, Mg, Si, S, Cl, Ar, Br, Tl, Pb) the conventional value. Z = 1-56 and 72-83; Tc has no
//!   standard atomic weight, the lanthanides are not tabulated here.
//! - **Monoisotopic masses** ([`monoisotopic_mass`], u): the mass of the most abundant isotope
//!   (abundances: M. Berglund, M. E. Wieser, Pure Appl. Chem. 2011, 83, 397, DOI:
//!   10.1351/PAC-REP-10-06-02, as NIST's "Atomic Weights and Isotopic Compositions" lists them)
//!   from the Atomic Mass Evaluation 2020 (W. J. Huang, M. Wang, F. G. Kondev, G. Audi, S. Naimi,
//!   Chinese Phys. C 2021, 45, 030002, DOI: 10.1088/1674-1137/abddb0; M. Wang et al., Chinese
//!   Phys. C 2021, 45, 030003, DOI:
//!   10.1088/1674-1137/abddaf).
//! - **First ionization energies** ([`ionization_energy_ev`], eV): NIST Atomic Spectra Database,
//!   version 5.12 (A. Kramida, Yu. Ralchenko, J. Reader and NIST ASD Team, 2024, DOI:
//!   10.18434/T4W30F), read 2026-12-07.
//! - **Static dipole polarizabilities** of the neutral atoms ([`polarizability_au`], atomic
//!   units): the recommended values of P. Schwerdtfeger, J. K. Nagle, "2018 Table of static
//!   dipole polarizabilities of the neutral elements in the periodic table", Mol. Phys. 2019,
//!   117, 1200-1225 (DOI: 10.1080/00268976.2018.1535143), in the update of the authors dated
//!   2023-07-17. Its value of C is printed "11.3 +-04" there (the value itself is not in doubt).
//! - **Sanderson electronegativities** ([`sanderson_electronegativity`]): R. T. Sanderson,
//!   J. Am. Chem. Soc. 1983, 105, 2259-2261 (DOI: 10.1021/ja00346a026) and Polar Covalence
//!   (Academic Press, 1983). NOT checked against the original: the values are those of a data
//!   handbook that cites these works; for elements with several oxidation states the value of
//!   the group state. Where reprints disagree (Li, Na, Ca, Ba, As, Cd) the table takes the
//!   three-decimal values that belong to the same set as every other entry (H 2.592, C 2.746,
//!   K 0.445, Rb 0.312, Cs 0.220, Sr 0.721) and keep its trends down a group (Li 0.670 > Na
//!   0.560 > K 0.445; Ca 0.946 > Sr 0.721 > Ba 0.651); the other reprints' Li 0.886 and Na
//!   0.835 break them. Only the main-group elements, Zn, Cd and Hg, and the noble gases Ne to
//!   Xe (these four with two decimals, from another table).
//! - **Van der Waals volumes** ([`vdw_volume_angstrom3`], Angstrom^3): `4/3 pi r^3` of an
//!   isolated atom with the radius of A. Bondi (J. Phys. Chem. 1964, 68, 441, DOI:
//!   10.1021/j100785a001; [`crate::elements::bondi_radius_angstrom`]), and for the main-group
//!   elements Bondi does not give, the radius of M. Mantina, A. C. Chamberlin, R. Valero,
//!   C. J. Cramer, D. G. Truhlar, J. Phys. Chem. A 2009, 113, 5806-5812 (DOI: 10.1021/jp8111556,
//!   Table 12).
//! - **Valence electrons and principal quantum numbers** of the main-group elements
//!   ([`valence_electrons`], [`principal_quantum_number`]) for the valence delta values of L. B.
//!   Kier and L. H. Hall, `delta_v = (Z_v - h) / (Z - Z_v - 1)` (J. Pharm. Sci. 1983, 72, 1170,
//!   DOI: 10.1002/jps.2600721016).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::elements::{bondi_radius_angstrom, symbol};
use crate::error::{DescriptorError, Result};

/// Cubic Angstrom per cubic Bohr (`0.529177210903^3`), the factor from atomic units of
/// polarizability (`4 pi epsilon_0 a_0^3`) to polarizability volumes in Angstrom^3.
pub const ANGSTROM3_PER_BOHR3: f64 = 0.148_184_711_4;
/// Hartree per eV (CODATA 2018).
pub const HARTREE_PER_EV: f64 = 1.0 / 27.211_386_245_988;

/// The standard atomic weight of element `z` (u).
pub fn atomic_weight(z: u8) -> Option<f64> {
    Some(match z {
        1 => 1.008,
        2 => 4.002_602,
        3 => 6.94,
        4 => 9.012_183_1,
        5 => 10.81,
        6 => 12.011,
        7 => 14.007,
        8 => 15.999,
        9 => 18.998_403_162,
        10 => 20.1797,
        11 => 22.989_769_28,
        12 => 24.305,
        13 => 26.981_538_4,
        14 => 28.085,
        15 => 30.973_761_998,
        16 => 32.06,
        17 => 35.45,
        18 => 39.95,
        19 => 39.0983,
        20 => 40.078,
        21 => 44.955_907,
        22 => 47.867,
        23 => 50.9415,
        24 => 51.9961,
        25 => 54.938_043,
        26 => 55.845,
        27 => 58.933_194,
        28 => 58.6934,
        29 => 63.546,
        30 => 65.38,
        31 => 69.723,
        32 => 72.630,
        33 => 74.921_595,
        34 => 78.971,
        35 => 79.904,
        36 => 83.798,
        37 => 85.4678,
        38 => 87.62,
        39 => 88.905_838,
        40 => 91.222,
        41 => 92.906_37,
        42 => 95.95,
        44 => 101.07,
        45 => 102.905_49,
        46 => 106.42,
        47 => 107.8682,
        48 => 112.414,
        49 => 114.818,
        50 => 118.710,
        51 => 121.760,
        52 => 127.60,
        53 => 126.904_47,
        54 => 131.293,
        55 => 132.905_451_96,
        56 => 137.327,
        72 => 178.486,
        73 => 180.947_88,
        74 => 183.84,
        75 => 186.207,
        76 => 190.23,
        77 => 192.217,
        78 => 195.084,
        79 => 196.966_570,
        80 => 200.592,
        81 => 204.38,
        82 => 207.2,
        83 => 208.980_40,
        _ => return None,
    })
}

/// The mass (u) of the most abundant isotope of element `z`.
pub fn monoisotopic_mass(z: u8) -> Option<f64> {
    Some(match z {
        1 => 1.007_825_031_898,
        2 => 4.002_603_254_13,
        3 => 7.016_003_434_26,
        4 => 9.012_183_062,
        5 => 11.009_305_166,
        6 => 12.0,
        7 => 14.003_074_004_25,
        8 => 15.994_914_619_26,
        9 => 18.998_403_162_07,
        10 => 19.992_440_175_25,
        11 => 22.989_769_281_95,
        12 => 23.985_041_689,
        13 => 26.981_538_408,
        14 => 27.976_926_534_42,
        15 => 30.973_761_997_68,
        16 => 31.972_071_173_54,
        17 => 34.968_852_694,
        18 => 39.962_383_122_04,
        19 => 38.963_706_484_82,
        20 => 39.962_590_850,
        21 => 44.955_907_051,
        22 => 47.947_940_677,
        23 => 50.943_957_664,
        24 => 51.940_504_714,
        25 => 54.938_043_040,
        26 => 55.934_935_537,
        27 => 58.933_193_524,
        28 => 57.935_341_650,
        29 => 62.929_597_119,
        30 => 63.929_141_776,
        31 => 68.925_573_528,
        32 => 73.921_177_760,
        33 => 74.921_594_562,
        34 => 79.916_521_761,
        35 => 78.918_337_574,
        36 => 83.911_497_727_08,
        37 => 84.911_789_736_04,
        38 => 87.905_612_253,
        39 => 88.905_838_156,
        40 => 89.904_698_755,
        41 => 92.906_373_170,
        42 => 97.905_403_609,
        44 => 101.904_340_312,
        45 => 102.905_494_081,
        46 => 105.903_480_287,
        47 => 106.905_091_509,
        48 => 113.903_364_998,
        49 => 114.903_878_772,
        50 => 119.902_202_557,
        51 => 120.903_811_353,
        52 => 129.906_222_745,
        53 => 126.904_472_592,
        54 => 131.904_155_083_46,
        55 => 132.905_451_958,
        56 => 137.905_247_059,
        72 => 179.946_559_537,
        73 => 180.947_998_528,
        74 => 183.950_933_180,
        75 => 186.955_752_217,
        76 => 191.961_478_765,
        77 => 192.962_923_753,
        78 => 194.964_794_325,
        79 => 196.966_570_103,
        80 => 201.970_643_604,
        81 => 204.974_427_318,
        82 => 207.976_652_005,
        83 => 208.980_398_599,
        _ => return None,
    })
}

/// The first ionization energy (eV) of element `z`.
pub fn ionization_energy_ev(z: u8) -> Option<f64> {
    Some(match z {
        1 => 13.598_434_599_702,
        2 => 24.587_389_011,
        3 => 5.391_714_996,
        4 => 9.322_699,
        5 => 8.298_019,
        6 => 11.260_288_0,
        7 => 14.534_13,
        8 => 13.618_055,
        9 => 17.422_82,
        10 => 21.564_541,
        11 => 5.139_076_96,
        12 => 7.646_236,
        13 => 5.985_769,
        14 => 8.151_68,
        15 => 10.486_686,
        16 => 10.360_016_7,
        17 => 12.967_633,
        18 => 15.759_611_9,
        19 => 4.340_663_73,
        20 => 6.113_154_921_0,
        21 => 6.561_49,
        22 => 6.828_120,
        23 => 6.746_187,
        24 => 6.766_51,
        25 => 7.434_038_0,
        26 => 7.902_468_1,
        27 => 7.881_01,
        28 => 7.639_878,
        29 => 7.726_380,
        30 => 9.394_197,
        31 => 5.999_302_0,
        32 => 7.899_435,
        33 => 9.788_55,
        34 => 9.752_368,
        35 => 11.813_81,
        36 => 13.999_605_5,
        37 => 4.177_128_1,
        38 => 5.694_867_45,
        39 => 6.217_26,
        40 => 6.634_126,
        41 => 6.758_85,
        42 => 7.092_43,
        43 => 7.119_38,
        44 => 7.360_50,
        45 => 7.458_90,
        46 => 8.336_839,
        47 => 7.576_234,
        48 => 8.993_820,
        49 => 5.786_355_8,
        50 => 7.343_918,
        51 => 8.608_389,
        52 => 9.009_808,
        53 => 10.451_236,
        54 => 12.129_843_7,
        55 => 3.893_905_727_43,
        56 => 5.211_664_6,
        72 => 6.825_070,
        73 => 7.549_571,
        74 => 7.864_03,
        75 => 7.833_52,
        76 => 8.438_23,
        77 => 8.967_02,
        78 => 8.958_83,
        79 => 9.225_554,
        80 => 10.437_504,
        81 => 6.108_287_3,
        82 => 7.416_679_9,
        83 => 7.285_516,
        _ => return None,
    })
}

/// The static dipole polarizability (atomic units) of the neutral atom of element `z`.
pub fn polarizability_au(z: u8) -> Option<f64> {
    Some(match z {
        1 => 4.507_11,
        2 => 1.383_75,
        3 => 164.1125,
        4 => 37.74,
        5 => 20.5,
        6 => 11.3,
        7 => 7.4,
        8 => 5.3,
        9 => 3.74,
        10 => 2.661_10,
        11 => 162.7,
        12 => 71.2,
        13 => 57.8,
        14 => 37.3,
        15 => 25.0,
        16 => 19.4,
        17 => 14.6,
        18 => 11.083,
        19 => 289.7,
        20 => 160.8,
        21 => 97.0,
        22 => 87.0,
        23 => 87.0,
        24 => 83.0,
        25 => 68.0,
        26 => 62.0,
        27 => 55.0,
        28 => 49.0,
        29 => 46.5,
        30 => 38.67,
        31 => 50.0,
        32 => 40.0,
        33 => 30.0,
        34 => 28.9,
        35 => 21.0,
        36 => 16.78,
        37 => 319.8,
        38 => 197.2,
        39 => 162.0,
        40 => 112.0,
        41 => 98.0,
        42 => 87.0,
        43 => 79.0,
        44 => 72.0,
        45 => 66.0,
        46 => 26.14,
        47 => 55.0,
        48 => 46.0,
        49 => 65.0,
        50 => 53.0,
        51 => 43.0,
        52 => 38.0,
        53 => 32.9,
        54 => 27.32,
        55 => 400.9,
        56 => 272.0,
        72 => 103.0,
        73 => 74.0,
        74 => 68.0,
        75 => 62.0,
        76 => 57.0,
        77 => 54.0,
        78 => 48.0,
        79 => 36.0,
        80 => 33.91,
        81 => 50.0,
        82 => 47.0,
        83 => 48.0,
        _ => return None,
    })
}

/// Sanderson's electronegativity of element `z` (see the module text: from a reprint, not
/// checked against the original).
pub fn sanderson_electronegativity(z: u8) -> Option<f64> {
    Some(match z {
        1 => 2.592,
        // Li: 0.670 (another reprint 0.886).
        3 => 0.670,
        4 => 1.810,
        5 => 2.275,
        6 => 2.746,
        7 => 3.194,
        8 => 3.654,
        9 => 4.000,
        10 => 4.50,
        // Na: 0.560 (another reprint 0.835).
        11 => 0.560,
        12 => 1.318,
        13 => 1.714,
        14 => 2.138,
        15 => 2.515,
        16 => 2.957,
        17 => 3.475,
        18 => 3.31,
        19 => 0.445,
        // Ca: 0.946 (rounded 0.95 elsewhere).
        20 => 0.946,
        30 => 2.223,
        31 => 2.419,
        32 => 2.618,
        // As: 2.816 (rounded 2.82 elsewhere).
        33 => 2.816,
        34 => 3.014,
        35 => 3.219,
        36 => 2.91,
        37 => 0.312,
        38 => 0.721,
        // Cd: 1.978 (rounded 1.98 elsewhere).
        48 => 1.978,
        49 => 2.138,
        50 => 2.298,
        51 => 2.458,
        52 => 2.618,
        53 => 2.778,
        54 => 2.34,
        55 => 0.220,
        // Ba: 0.651 (another reprint 0.683).
        56 => 0.651,
        80 => 2.195,
        81 => 2.246,
        82 => 2.291,
        83 => 2.342,
        _ => return None,
    })
}

/// The radius (Angstrom) of Mantina et al. (2009) for the main-group elements without a radius
/// of Bondi.
fn mantina_radius_angstrom(z: u8) -> Option<f64> {
    Some(match z {
        4 => 1.53,
        5 => 1.92,
        13 => 1.84,
        20 => 2.31,
        32 => 2.11,
        37 => 3.03,
        38 => 2.49,
        51 => 2.06,
        55 => 3.43,
        56 => 2.68,
        83 => 2.07,
        84 => 1.97,
        85 => 2.02,
        86 => 2.20,
        87 => 3.48,
        88 => 2.83,
        _ => return None,
    })
}

/// The van der Waals volume (Angstrom^3) of an isolated atom of element `z`.
pub fn vdw_volume_angstrom3(z: u8) -> Option<f64> {
    let r = bondi_radius_angstrom(z).or_else(|| mantina_radius_angstrom(z))?;
    Some(4.0 / 3.0 * core::f64::consts::PI * r * r * r)
}

/// The valence electrons of a main-group element `z` (groups 1, 2, 13-17); `None` for the
/// d- and f-block and the noble gases.
pub fn valence_electrons(z: u8) -> Option<u8> {
    Some(match z {
        1 | 3 | 11 | 19 | 37 | 55 => 1,
        4 | 12 | 20 | 38 | 56 => 2,
        5 | 13 | 31 | 49 | 81 => 3,
        6 | 14 | 32 | 50 | 82 => 4,
        7 | 15 | 33 | 51 | 83 => 5,
        8 | 16 | 34 | 52 | 84 => 6,
        9 | 17 | 35 | 53 | 85 => 7,
        _ => return None,
    })
}

/// The principal quantum number of the valence shell of element `z` (its period).
pub fn principal_quantum_number(z: u8) -> u8 {
    match z {
        0..=2 => 1,
        3..=10 => 2,
        11..=18 => 3,
        19..=36 => 4,
        37..=54 => 5,
        55..=86 => 6,
        _ => 7,
    }
}

/// An atomic property used as a weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weight {
    /// The standard atomic weight (u).
    Mass,
    /// The van der Waals volume (Angstrom^3).
    Volume,
    /// Sanderson's electronegativity.
    Electronegativity,
    /// The polarizability volume (Angstrom^3).
    Polarizability,
    /// The first ionization energy (eV).
    IonizationEnergy,
    /// One for every atom.
    Unit,
}

impl Weight {
    /// The value for element `z` in the unit of [`Weight::unit`].
    pub fn of(self, z: u8) -> Option<f64> {
        match self {
            Self::Mass => atomic_weight(z),
            Self::Volume => vdw_volume_angstrom3(z),
            Self::Electronegativity => sanderson_electronegativity(z),
            Self::Polarizability => polarizability_au(z).map(|a| a * ANGSTROM3_PER_BOHR3),
            Self::IonizationEnergy => ionization_energy_ev(z),
            Self::Unit => Some(1.0),
        }
    }

    /// The name in messages.
    pub fn label(self) -> &'static str {
        match self {
            Self::Mass => "atomic mass",
            Self::Volume => "van der Waals volume",
            Self::Electronegativity => "Sanderson electronegativity",
            Self::Polarizability => "polarizability",
            Self::IonizationEnergy => "first ionization energy",
            Self::Unit => "unit weight",
        }
    }

    /// The unit of the values.
    pub fn unit(self) -> &'static str {
        match self {
            Self::Mass => "u",
            Self::Volume | Self::Polarizability => "angstrom^3",
            Self::IonizationEnergy => "ev",
            Self::Electronegativity | Self::Unit => "",
        }
    }

    /// The weights of the elements `z`, or an error naming the first element without one.
    pub fn of_all(self, z: &[u8]) -> Result<Vec<f64>> {
        z.iter()
            .enumerate()
            .map(|(k, &e)| {
                self.of(e).ok_or_else(|| {
                    DescriptorError::new(format!(
                        "no {} for {} (atom {}) in the table of this crate",
                        self.label(),
                        symbol(e),
                        k + 1
                    ))
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_cover_the_organic_elements() {
        for z in [1u8, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53] {
            for w in [
                Weight::Mass,
                Weight::Volume,
                Weight::Electronegativity,
                Weight::Polarizability,
                Weight::IonizationEnergy,
            ] {
                assert!(w.of(z).is_some_and(|v| v > 0.0), "{z} {w:?}");
            }
            assert!(monoisotopic_mass(z).is_some());
        }
        // The most abundant isotope is lighter than the mean for Cl (35 vs 35.45), and C-12
        // defines the unit.
        assert_eq!(monoisotopic_mass(6), Some(12.0));
        assert!(monoisotopic_mass(17).unwrap_or(0.0) < atomic_weight(17).unwrap_or(0.0));
        // Volume of carbon from Bondi's 1.70 Angstrom.
        let v = vdw_volume_angstrom3(6).unwrap_or(0.0);
        assert!((v - 4.0 / 3.0 * core::f64::consts::PI * 1.7f64.powi(3)).abs() < 1e-12);
        assert!(
            vdw_volume_angstrom3(5).is_some(),
            "boron from Mantina et al."
        );
        assert!(atomic_weight(43).is_none() && sanderson_electronegativity(26).is_none());
        assert_eq!(principal_quantum_number(17), 3);
        assert_eq!(valence_electrons(35), Some(7));
        assert!(Weight::Electronegativity.of_all(&[6, 26]).is_err());
        // Hydrogen's polarizability, 4.507 a.u. = 0.6679 Angstrom^3.
        let h = Weight::Polarizability.of(1).unwrap_or(0.0);
        assert!((h - 0.6679).abs() < 1e-4, "{h}");
    }
}
