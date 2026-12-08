//! The elements: symbols, standard atomic weights, covalent radii by bond order, the usual
//! valences of the SMILES organic subset and the van der Waals radii used for contact checks.
//!
//! - Covalent radii: P. Pyykko, M. Atsumi, Chem. Eur. J. 2009, 15, 186-197 (single bonds,
//!   DOI 10.1002/chem.200800987) and 12770-12779 (double and triple bonds,
//!   DOI 10.1002/chem.200901472); the same tables as `mopt_rs::parameters::covalent`.
//! - Atomic weights: the conventional standard atomic weights of IUPAC (CIAAW 2021); the mass
//!   number of the longest-lived isotope for the elements without one.
//! - Van der Waals radii: A. Bondi, J. Phys. Chem. 1964, 68, 441-451, as used by the structure
//!   editor of mmff-rs (`vdw_radius` of `src/editing.rs`, v0.2.9): 2.0 Angstrom for the others.
//! - Valences of the organic subset: the OpenSMILES specification (opensmiles.org), section
//!   "Organic subset".
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

/// Element symbols for `Z = 0..=118`; `Z = 0` is the wildcard atom `*` of SMILES.
const SYMBOLS: [&str; 119] = [
    "*", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Standard atomic weights (g/mol) for `Z = 0..=118`.
const WEIGHTS: [f64; 119] = [
    0.0, 1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180, 22.990,
    24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.95, 39.098, 40.078, 44.956, 47.867, 50.942,
    51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38, 69.723, 72.630, 74.922, 78.971, 79.904,
    83.798, 85.468, 87.62, 88.906, 91.224, 92.906, 95.95, 97.0, 101.07, 102.91, 106.42, 107.87,
    112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91,
    144.24, 145.0, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26, 168.93, 173.05, 174.97,
    178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59, 204.38, 207.2, 208.98,
    209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.04, 231.04, 238.03, 237.0, 244.0, 243.0, 247.0,
    247.0, 251.0, 252.0, 257.0, 258.0, 259.0, 266.0, 267.0, 268.0, 269.0, 270.0, 269.0, 278.0,
    281.0, 282.0, 285.0, 286.0, 289.0, 290.0, 293.0, 294.0, 294.0,
];

/// Single-bond covalent radii in Angstrom for `Z = 0..=118` (`Z = 0`: 1.00).
const SINGLE: [f64; 119] = [
    1.00, 0.32, 0.46, 1.33, 1.02, 0.85, 0.75, 0.71, 0.63, 0.64, 0.67, 1.55, 1.39, 1.26, 1.16, 1.11,
    1.03, 0.99, 0.96, 1.96, 1.71, 1.48, 1.36, 1.34, 1.22, 1.19, 1.16, 1.11, 1.10, 1.12, 1.18, 1.24,
    1.24, 1.21, 1.16, 1.14, 1.17, 2.10, 1.85, 1.63, 1.54, 1.47, 1.38, 1.28, 1.25, 1.25, 1.20, 1.28,
    1.36, 1.42, 1.40, 1.40, 1.36, 1.33, 1.31, 2.32, 1.96, 1.80, 1.63, 1.76, 1.74, 1.73, 1.72, 1.68,
    1.69, 1.68, 1.67, 1.66, 1.65, 1.64, 1.70, 1.62, 1.52, 1.46, 1.37, 1.31, 1.29, 1.22, 1.23, 1.24,
    1.33, 1.44, 1.44, 1.51, 1.45, 1.47, 1.42, 2.23, 2.01, 1.86, 1.75, 1.69, 1.70, 1.71, 1.72, 1.66,
    1.66, 1.68, 1.68, 1.65, 1.67, 1.73, 1.76, 1.61, 1.57, 1.49, 1.43, 1.41, 1.34, 1.29, 1.28, 1.21,
    1.22, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57,
];

/// Double-bond covalent radii in Angstrom for `Z = 0..=118`.
const DOUBLE: [f64; 119] = [
    1.00, 0.32, 0.46, 1.24, 0.90, 0.78, 0.67, 0.60, 0.57, 0.59, 0.96, 1.60, 1.32, 1.13, 1.07, 1.02,
    0.94, 0.95, 1.07, 1.93, 1.47, 1.16, 1.17, 1.12, 1.11, 1.05, 1.09, 1.03, 1.01, 1.15, 1.20, 1.17,
    1.11, 1.14, 1.07, 1.09, 1.21, 2.02, 1.57, 1.30, 1.27, 1.25, 1.21, 1.20, 1.14, 1.10, 1.17, 1.39,
    1.44, 1.36, 1.30, 1.33, 1.28, 1.29, 1.35, 2.09, 1.61, 1.39, 1.37, 1.38, 1.37, 1.35, 1.34, 1.34,
    1.35, 1.35, 1.33, 1.33, 1.33, 1.31, 1.29, 1.31, 1.28, 1.26, 1.20, 1.19, 1.16, 1.15, 1.12, 1.21,
    1.42, 1.42, 1.35, 1.41, 1.35, 1.38, 1.45, 2.18, 1.73, 1.53, 1.43, 1.38, 1.34, 1.36, 1.35, 1.35,
    1.36, 1.39, 1.40, 1.40, 1.41, 1.39, 1.59, 1.41, 1.40, 1.36, 1.28, 1.28, 1.25, 1.25, 1.16, 1.16,
    1.37, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57,
];

/// Triple-bond covalent radii in Angstrom for `Z = 0..=118`.
const TRIPLE: [f64; 119] = [
    1.00, 0.32, 0.46, 1.24, 0.85, 0.73, 0.60, 0.54, 0.53, 0.53, 0.96, 1.60, 1.27, 1.11, 1.02, 0.94,
    0.95, 0.93, 0.96, 1.93, 1.33, 1.14, 1.08, 1.06, 1.03, 1.03, 1.02, 0.96, 1.01, 1.20, 1.20, 1.21,
    1.21, 1.06, 1.07, 1.10, 1.08, 2.02, 1.39, 1.24, 1.21, 1.16, 1.13, 1.10, 1.03, 1.06, 1.12, 1.37,
    1.44, 1.46, 1.32, 1.27, 1.21, 1.25, 1.22, 2.09, 1.49, 1.39, 1.31, 1.28, 1.37, 1.35, 1.34, 1.34,
    1.32, 1.35, 1.33, 1.33, 1.33, 1.31, 1.29, 1.31, 1.21, 1.19, 1.15, 1.10, 1.09, 1.07, 1.10, 1.23,
    1.42, 1.50, 1.37, 1.35, 1.29, 1.38, 1.33, 2.18, 1.59, 1.40, 1.36, 1.29, 1.18, 1.16, 1.35, 1.35,
    1.36, 1.39, 1.40, 1.40, 1.41, 1.39, 1.59, 1.41, 1.31, 1.26, 1.21, 1.19, 1.18, 1.13, 1.12, 1.18,
    1.30, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57,
];

/// The largest atomic number.
pub const MAX_Z: u8 = 118;

/// The symbol of element `z` (`"*"` for 0, `None` above 118).
pub fn symbol(z: u8) -> Option<&'static str> {
    SYMBOLS.get(usize::from(z)).copied()
}

/// The atomic number of the element symbol `s` (case-sensitive: `"Cl"`, not `"CL"`).
pub fn atomic_number(s: &str) -> Option<u8> {
    SYMBOLS
        .iter()
        .position(|&x| x == s)
        .and_then(|z| u8::try_from(z).ok())
}

/// The atomic number of `s` read without regard to case (`"CL"`, `"cl"`, `"Cl"`).
pub fn atomic_number_any_case(s: &str) -> Option<u8> {
    SYMBOLS
        .iter()
        .position(|&x| x.eq_ignore_ascii_case(s))
        .and_then(|z| u8::try_from(z).ok())
}

/// The standard atomic weight of element `z` in g/mol (0 for the wildcard).
pub fn atomic_weight(z: u8) -> f64 {
    WEIGHTS.get(usize::from(z)).copied().unwrap_or(0.0)
}

/// The covalent radius of element `z` in Angstrom for a bond of order 1, 2 or 3 (other
/// orders: single; an aromatic bond takes the mean of the single and double radii).
pub fn covalent_radius(z: u8, order: f64) -> f64 {
    let k = usize::from(z).min(118);
    if order >= 2.75 {
        TRIPLE[k]
    } else if order >= 1.75 {
        DOUBLE[k]
    } else if order > 1.25 {
        0.5 * (SINGLE[k] + DOUBLE[k])
    } else {
        SINGLE[k]
    }
}

/// The single-bond covalent radius of element `z` in Angstrom.
pub fn single_radius(z: u8) -> f64 {
    SINGLE[usize::from(z).min(118)]
}

/// The van der Waals radius of element `z` in Angstrom used for contact checks.
pub fn vdw_radius(z: u8) -> f64 {
    match z {
        1 => 1.20,
        6 => 1.70,
        7 => 1.55,
        8 => 1.52,
        9 => 1.47,
        15 | 16 => 1.80,
        17 => 1.75,
        35 => 1.85,
        53 => 1.98,
        _ => 2.0,
    }
}

/// Whether element `z` belongs to the organic subset of SMILES (written without brackets).
pub fn organic_subset(z: u8) -> bool {
    matches!(z, 0 | 5 | 6 | 7 | 8 | 9 | 15 | 16 | 17 | 35 | 53)
}

/// The valences of the organic-subset element `z` in ascending order (empty for the others).
pub fn default_valences(z: u8) -> &'static [u32] {
    match z {
        5 => &[3],
        6 => &[4],
        7 | 15 => &[3, 5],
        8 => &[2],
        16 => &[2, 4, 6],
        9 | 17 | 35 | 53 => &[1],
        _ => &[],
    }
}

/// The usual valence of element `z` with formal charge `charge`: the number of bonds (with
/// hydrogens) of the neutral or charged atom in its common state, `None` for elements without
/// one (metals, noble gases). An atom with a charge is treated as its isoelectronic neighbour:
/// N+ like C (4), O+ like N (3), N- like O (2), C- like N (3), C+ like B (3), B- like C (4).
pub fn usual_valence(z: u8, charge: i8) -> Option<u32> {
    let group = match z {
        1 => 1,
        5 | 13 | 31 => 3,
        6 | 14 | 32 | 50 => 4,
        7 | 15 | 33 | 51 => 5,
        8 | 16 | 34 | 52 => 6,
        9 | 17 | 35 | 53 => 7,
        _ => return None,
    };
    // Electrons of the valence shell after the charge, and the bonds they make.
    let electrons = group - i32::from(charge);
    if z == 1 {
        return (charge == 0).then_some(1);
    }
    let bonds = match electrons {
        1..=4 => electrons,
        5..=7 => 8 - electrons,
        _ => return None,
    };
    u32::try_from(bonds).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbols_round_trip() {
        for z in 0..=MAX_Z {
            let s = symbol(z).unwrap();
            assert_eq!(atomic_number(s), Some(z));
        }
        assert_eq!(atomic_number("Cl"), Some(17));
        assert_eq!(atomic_number_any_case("CL"), Some(17));
        assert_eq!(atomic_number("Xx"), None);
    }

    #[test]
    fn usual_valences_of_ions() {
        assert_eq!(usual_valence(7, 1), Some(4));
        assert_eq!(usual_valence(8, 1), Some(3));
        assert_eq!(usual_valence(8, -1), Some(1));
        assert_eq!(usual_valence(6, -1), Some(3));
        assert_eq!(usual_valence(5, -1), Some(4));
        assert_eq!(usual_valence(6, 0), Some(4));
        assert_eq!(usual_valence(26, 0), None);
    }
}
