//! Further global and local reactivity descriptors of conceptual density-functional theory,
//! from the ionization potential `I` and electron affinity `A` (vertical, from the energies of
//! the ions, or by Koopmans' theorem from the orbital energies, `I = -e_HOMO`, `A = -e_LUMO`;
//! T. Koopmans, Physica 1934, 1, 104, DOI: 10.1016/S0031-8914(34)90011-2) and the condensed
//! Fukui functions. As in [`crate::electronic`]: hardness `eta = I - A`, chemical potential
//! `mu = -(I + A)/2`, electrophilicity `omega = mu^2 / (2 eta)` (R. G. Parr, R. G. Pearson,
//! J. Am. Chem. Soc. 1983, 105, 7512, DOI: 10.1021/ja00364a005; R. G. Parr, L. v. Szentpaly,
//! S. Liu, J. Am. Chem. Soc. 1999, 121, 1922, DOI: 10.1021/ja983494x).
//!
//! - Softness `S = 1 / eta` and the local softnesses `s_k+- = S f_k+-` (W. Yang, W. J. Mortier,
//!   J. Am. Chem. Soc. 1986, 108, 5708, DOI: 10.1021/ja00279a008).
//! - The largest number of electrons the molecule takes up, `Delta N_max = -mu / eta` (Parr,
//!   Szentpaly, Liu 1999).
//! - The electron-donating and -accepting powers `omega- = (3I + A)^2 / (16 (I - A))`,
//!   `omega+ = (I + 3A)^2 / (16 (I - A))` (J. L. Gazquez, A. Cedillo, A. Vela, J. Phys. Chem. A
//!   2007, 111, 1966, DOI: 10.1021/jp065459f).
//! - Electrofugality `(3I - A)^2 / (8 (I - A)) = I + omega` and nucleofugality
//!   `(I - 3A)^2 / (8 (I - A)) = -A + omega` (P. W. Ayers, J. S. M. Anderson, L. J. Bartolotti,
//!   Int. J. Quantum Chem. 2005, 101, 520, DOI: 10.1002/qua.20307).
//! - The local philicities `omega_k+- = omega f_k+-` (P. K. Chattaraj, B. Maiti, U. Sarkar,
//!   J. Phys. Chem. A 2003, 107, 4973, DOI: 10.1021/jp034707u).
//!
//! All in Hartree (softness per Hartree). Not defined where `I <= A` (NaN).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

/// The global descriptors of one pair `I`, `A`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Global {
    /// `I`.
    pub ip: f64,
    /// `A`.
    pub ea: f64,
    /// `eta = I - A`.
    pub hardness: f64,
    /// `mu = -(I + A)/2`.
    pub chemical_potential: f64,
    /// `omega = mu^2 / (2 eta)`.
    pub electrophilicity: f64,
    /// `S = 1 / eta`.
    pub softness: f64,
    /// `-mu / eta`.
    pub max_charge_transfer: f64,
    /// `omega-`.
    pub donating: f64,
    /// `omega+`.
    pub accepting: f64,
    /// `I + omega`.
    pub electrofugality: f64,
    /// `-A + omega`.
    pub nucleofugality: f64,
}

/// The global descriptors of `ip` and `ea` (Hartree).
pub fn global(ip: f64, ea: f64) -> Global {
    let eta = ip - ea;
    let ok = eta > 0.0 && ip.is_finite() && ea.is_finite();
    let d = |v: f64| if ok { v } else { f64::NAN };
    let mu = -(ip + ea) / 2.0;
    Global {
        ip,
        ea,
        hardness: eta,
        chemical_potential: mu,
        electrophilicity: d(mu * mu / (2.0 * eta)),
        softness: d(1.0 / eta),
        max_charge_transfer: d(-mu / eta),
        donating: d((3.0 * ip + ea).powi(2) / (16.0 * eta)),
        accepting: d((ip + 3.0 * ea).powi(2) / (16.0 * eta)),
        electrofugality: d((3.0 * ip - ea).powi(2) / (8.0 * eta)),
        nucleofugality: d((ip - 3.0 * ea).powi(2) / (8.0 * eta)),
    }
}

/// The local softnesses and philicities of the condensed Fukui functions `f` (one of the
/// signs) with the global descriptors `g`: `(s_k, omega_k)` of every atom.
pub fn local(g: &Global, f: &[f64]) -> (Vec<f64>, Vec<f64>) {
    (
        f.iter().map(|x| g.softness * x).collect(),
        f.iter().map(|x| g.electrophilicity * x).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identities_of_the_global_descriptors() {
        let (i, a) = (0.40, 0.05);
        let g = global(i, a);
        assert!((g.electrofugality - (i + g.electrophilicity)).abs() < 1e-15);
        assert!((g.nucleofugality - (-a + g.electrophilicity)).abs() < 1e-15);
        // omega+ - omega- = -(I + A)/2 ... = mu: (I+3A)^2 - (3I+A)^2 = -8 (I^2 - A^2).
        assert!((g.accepting - g.donating - g.chemical_potential).abs() < 1e-15);
        assert!((g.softness * g.hardness - 1.0).abs() < 1e-15);
        assert!(global(0.1, 0.2).softness.is_nan());
        let (s, w) = local(&g, &[0.5, 0.25]);
        assert!(
            (s[0] - 0.5 / 0.35).abs() < 1e-12 && (w[1] - 0.25 * g.electrophilicity).abs() < 1e-15
        );
    }
}
