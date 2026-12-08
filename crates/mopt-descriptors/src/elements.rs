//! Element data of the descriptors: van der Waals radii and the parameters of the bond types of
//! the aromaticity indices.
//!
//! - Van der Waals radii of A. Bondi, J. Phys. Chem. 1964, 68, 441-451 (DOI:
//!   10.1021/j100785a001), the radii of the steric descriptors and of the solvent-accessible
//!   surface ([`bondi_radius_angstrom`]); elements without a radius there have none here (the
//!   caller gives one, mopt-rs those of Alvarez). The table is the commonly reproduced set of
//!   the 38 elements of Bondi's 1964 paper; reprints of Bondi's radii disagree for Li (1.81 or
//!   1.82), Si (2.10 or 2.22), Ar (1.88 or 1.76), Br (1.83 or 1.85), Te (2.06 or 2.00) and, for
//!   the metals of A. Bondi, J. Phys. Chem. 1966, 70, 3006 (DOI: 10.1021/j100881a503), Cd (1.58
//!   or 1.62), Hg (1.55 or 1.70) and Pt (1.72 or 1.75): not checked against the papers.
//! - The bond types of HOMA, `R_opt` (Angstrom) and `alpha` (Angstrom^-2), of T. M. Krygowski,
//!   J. Chem. Inf. Comput. Sci. 1993, 33, 70-78 (DOI: 10.1021/ci00011a011): for each type
//!   `R_opt = (R_s + 2 R_d)/3` from the lengths of a single and a double bond and `alpha` such that
//!   the Kekule structure of those two lengths has HOMA = 0 (checked in the tests:
//!   `alpha = 2 / ((R_s - R_opt)^2 + (R_d - R_opt)^2)` with `R_d = R_opt - t`, `R_s = R_opt + 2t`).
//! - The constants `a` (Angstrom^2) and `b` of Gordy's relation `N = a / R^2 - b` between bond
//!   order and length (W. Gordy, J. Chem. Phys. 1947, 15, 305, DOI: 10.1063/1.1746501) as Bird's
//!   aromaticity index uses them (C. W. Bird, Tetrahedron 1985, 41, 1409, DOI:
//!   10.1016/S0040-4020(01)96543-3; Tetrahedron 1986, 42, 89, DOI:
//!   10.1016/S0040-4020(01)87405-6; Tetrahedron 1992, 48, 335, DOI:
//!   10.1016/S0040-4020(01)88145-X). The index depends on the ratio `b / a` only. Only C-C is
//!   checked (indirectly: Gordy orders of 6.80 / R^2 - 1.71 in a later paper); the others are
//!   to be checked against Table 1 of the 1985 paper.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

/// Bohr per Angstrom (CODATA 2018, as mopt-rs's units).
pub const ANGSTROM_TO_BOHR: f64 = 1.0 / BOHR_TO_ANGSTROM;
/// Angstrom per Bohr (CODATA 2018, as mopt-rs's units).
pub const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

/// The radius of the solvent probe of the solvent-accessible surface (water), Angstrom.
pub const PROBE_RADIUS_ANGSTROM: f64 = 1.4;

/// Bondi's van der Waals radius (Angstrom) of the element `z`, where the paper gives one.
pub fn bondi_radius_angstrom(z: u8) -> Option<f64> {
    Some(match z {
        1 => 1.20,
        2 => 1.40,
        3 => 1.82,
        6 => 1.70,
        7 => 1.55,
        8 => 1.52,
        9 => 1.47,
        10 => 1.54,
        11 => 2.27,
        12 => 1.73,
        14 => 2.10,
        15 => 1.80,
        16 => 1.80,
        17 => 1.75,
        18 => 1.88,
        19 => 2.75,
        28 => 1.63,
        29 => 1.40,
        30 => 1.39,
        31 => 1.87,
        33 => 1.85,
        34 => 1.90,
        35 => 1.85,
        36 => 2.02,
        46 => 1.63,
        47 => 1.72,
        48 => 1.58,
        49 => 1.93,
        50 => 2.17,
        52 => 2.06,
        53 => 1.98,
        54 => 2.16,
        78 => 1.72,
        79 => 1.66,
        80 => 1.55,
        81 => 1.96,
        82 => 2.02,
        92 => 1.86,
        _ => return None,
    })
}

/// The symbol of the element `z` (`"Z<number>"` beyond the table), for messages.
pub fn symbol(z: u8) -> String {
    const SYMBOLS: [&str; 87] = [
        "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P",
        "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh",
        "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re",
        "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    ];
    SYMBOLS
        .get(usize::from(z))
        .map_or_else(|| format!("Z{z}"), |s| (*s).to_string())
}

/// The elements of a bond in increasing order.
fn pair(a: u8, b: u8) -> (u8, u8) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// HOMA's `R_opt` (Angstrom) and `alpha` (Angstrom^-2) of the bond between the elements `a`
/// and `b` (Krygowski 1993), where the paper gives them.
pub fn homa_parameters(a: u8, b: u8) -> Option<(f64, f64)> {
    Some(match pair(a, b) {
        (6, 6) => (1.388, 257.7),
        (6, 7) => (1.334, 93.52),
        (6, 8) => (1.265, 157.38),
        (6, 15) => (1.698, 118.91),
        (6, 16) => (1.677, 94.09),
        (7, 7) => (1.309, 130.33),
        (7, 8) => (1.248, 57.21),
        _ => return None,
    })
}

/// The constants `a` (Angstrom^2) and `b` of Gordy's relation for the bond between `a` and
/// `b` as used by Bird's index, where they are given.
pub fn gordy_constants(a: u8, b: u8) -> Option<(f64, f64)> {
    Some(match pair(a, b) {
        (6, 6) => (6.80, 1.71),
        (6, 7) => (6.48, 2.00),
        (6, 8) => (5.75, 1.85),
        (6, 16) => (11.9, 2.59),
        (7, 7) => (5.28, 1.41),
        (7, 8) => (4.29, 0.75),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every HOMA type gives zero for its Kekule pair of lengths: `R_d = R_opt - t`,
    /// `R_s = R_opt + 2t` with `5 t^2 = 2 / alpha`; for C-C those are Krygowski's 1.349 and
    /// 1.467 Angstrom, for C-N 1.269 and 1.465.
    #[test]
    fn homa_types_give_zero_for_their_kekule_lengths() {
        for (a, b) in [(6, 6), (6, 7), (6, 8), (6, 15), (6, 16), (7, 7), (7, 8)] {
            let Some((r_opt, alpha)) = homa_parameters(a, b) else {
                continue;
            };
            let t = (2.0 / (5.0 * alpha)).sqrt();
            let (rd, rs) = (r_opt - t, r_opt + 2.0 * t);
            let homa = 1.0 - alpha / 2.0 * ((r_opt - rd).powi(2) + (r_opt - rs).powi(2));
            assert!(homa.abs() < 1e-12, "{a}-{b}: {homa}");
            assert!(((rs + 2.0 * rd) / 3.0 - r_opt).abs() < 1e-12);
        }
        let (r_opt, alpha) = homa_parameters(6, 6).unwrap_or((0.0, 0.0));
        let homa = 1.0 - alpha / 2.0 * ((r_opt - 1.349).powi(2) + (r_opt - 1.467).powi(2));
        assert!(homa.abs() < 2e-3, "{homa}");
        assert_eq!(homa_parameters(7, 6), homa_parameters(6, 7));
        assert!(homa_parameters(5, 7).is_none());
        assert_eq!(symbol(6), "C");
        assert_eq!(symbol(200), "Z200");
        assert_eq!(bondi_radius_angstrom(6), Some(1.70));
    }
}
