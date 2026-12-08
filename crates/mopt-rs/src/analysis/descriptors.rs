//! Electronic descriptors of a structure from its orbitals and from the energies and atomic
//! charges of the systems with one electron more and one less: Loewdin populations, the bond
//! orders of Mayer and of Wiberg, delocalization indices, spin populations, the global
//! descriptors of conceptual DFT, and the condensed Fukui functions with the dual descriptor.
//!
//! The formulas are those of the crate `mopt-descriptors` on plain matrices
//! ([`mopt_descriptors::electronic`], with their papers); this module turns the [`Orbitals`] of
//! a calculator into those matrices (the overlap, the spin densities, `S^1/2` by the symmetric
//! eigendecomposition of mopt-rs) and back. Where the orbitals come from is the business of the
//! caller (`workflow::descriptors`).
//!
//! With the overlap `S` of the atomic orbitals, the spin densities `P^a`, `P^b` (a closed shell:
//! `P^a = P^b = P/2`) and `P = P^a + P^b`:
//!
//! - **Loewdin populations** (P.-O. Loewdin, J. Chem. Phys. 1950, 18, 365): `N_A = sum_{mu in A}
//!   (S^1/2 P S^1/2)_mu,mu`, the charge `q_A = Z_A - N_A` with `Z_A` the electrons of the neutral
//!   atom in the basis (the valence electrons of a minimal valence basis).
//! - **Mayer bond orders** (I. Mayer, Chem. Phys. Lett. 1983, 97, 270; for open shells I. Mayer,
//!   Int. J. Quantum Chem. 1986, 29, 73): `B_AB = 2 sum_s sum_{mu in A, nu in B} (P^s S)_mu,nu
//!   (P^s S)_nu,mu`, which is `sum (PS)_mu,nu (PS)_nu,mu` for a closed shell.
//! - **Wiberg bond orders in the Loewdin basis** (K. B. Wiberg, Tetrahedron 1968, 24, 1083, for an
//!   orthonormal basis; the symmetrically orthogonalized atomic orbitals of Loewdin here):
//!   `W_AB = 2 sum_s sum_{mu in A, nu in B} ((S^1/2 P^s S^1/2)_mu,nu)^2`, which is also the
//!   delocalization index of the Loewdin atoms ([`delocalization_matrix`]).
//! - **Global descriptors** from the energies `E(N)`, `E(N+1)`, `E(N-1)` at the same structure
//!   (vertical): `IP = E(N-1) - E(N)`, `EA = E(N) - E(N+1)`; the chemical potential `mu = -(IP +
//!   EA)/2` (R. G. Parr, R. A. Donnelly, M. Levy, W. E. Palke, J. Chem. Phys. 1978, 68, 3801; R.
//!   G. Parr, W. Yang, Density-Functional Theory of Atoms and Molecules, Oxford 1989), the
//!   hardness `eta = IP - EA` (the convention of Parr and Yang's book; R. G. Parr, R. G. Pearson,
//!   J. Am. Chem. Soc. 1983, 105, 7512 defined half of it) and the electrophilicity `omega = mu^2 /
//!   (2 eta)` (R. G. Parr, L. v. Szentpaly, S. Liu, J. Am. Chem. Soc. 1999, 121, 1922).
//! - **Condensed Fukui functions** (W. Yang, W. J. Mortier, J. Am. Chem. Soc. 1986, 108, 5708)
//!   from atomic charges: `f+_A = q_A(N) - q_A(N+1)` (attack by a nucleophile),
//!   `f-_A = q_A(N-1) - q_A(N)` (by an electrophile), `f0_A = (f+_A + f-_A)/2` (by a radical),
//!   and the **dual descriptor** `Df_A = f+_A - f-_A` (C. Morell, A. Grand, A. Toro-Labbe,
//!   J. Phys. Chem. A 2005, 109, 205): positive where the site accepts electrons, negative where
//!   it gives them.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.4.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;
use mopt_descriptors::electronic as formulas;
use mopt_descriptors::matrix::Matrix;

pub use mopt_descriptors::electronic::{CondensedFukui, GlobalDescriptors};

use crate::domain::Orbitals;
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::{mul, symmetric_eigen};

/// The bond orders of a pair of atoms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondOrder {
    /// The first atom (0-based).
    pub a: usize,
    /// The second atom (0-based, `> a`).
    pub b: usize,
    /// Mayer.
    pub mayer: f64,
    /// Wiberg in the Loewdin basis.
    pub wiberg: f64,
}

/// The condensed Fukui functions of every atom from the atomic charges of the systems with
/// `N - 1`, `N` and `N + 1` electrons (module documentation).
pub fn condensed_fukui(
    minus: &[f64],
    neutral: &[f64],
    plus: &[f64],
) -> MoptResult<Vec<CondensedFukui>> {
    formulas::condensed_fukui(minus, neutral, plus).map_err(|e| MoptError::config(e.to_string()))
}

/// A matrix of faer as a plain one.
pub fn to_matrix(m: &Mat<f64>) -> Matrix {
    Matrix::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)])
}

fn err(e: mopt_descriptors::DescriptorError) -> MoptError {
    MoptError::linalg(e.to_string())
}

/// `S^1/2` of the overlap `s`.
fn square_root(s: &Mat<f64>) -> MoptResult<Mat<f64>> {
    let n = s.nrows();
    let (w, u) = symmetric_eigen(s)?;
    if (0..n).any(|k| w[k].is_nan() || w[k] <= 0.0) {
        return Err(MoptError::linalg(
            "the overlap of the atomic orbitals is not positive definite",
        ));
    }
    let scaled = Mat::from_fn(n, n, |i, k| u[(i, k)] * w[k].sqrt());
    Ok(mul(scaled.as_ref(), u.transpose()))
}

/// `S^1/2` of the overlap of `o` as a plain matrix.
pub fn overlap_root(o: &Orbitals) -> MoptResult<Matrix> {
    Ok(to_matrix(&square_root(&o.overlap)?))
}

/// The spin densities `[P^a, P^b]` of collinear orbitals; `None` for spinors.
pub fn spin_densities(o: &Orbitals) -> Option<[Matrix; 2]> {
    if o.spinors.is_some() {
        return None;
    }
    Some(match &o.beta {
        Some(beta) => [to_matrix(&o.alpha.density()), to_matrix(&beta.density())],
        None => {
            let half = to_matrix(&o.alpha.density()).scaled(0.5);
            [half.clone(), half]
        }
    })
}

/// The total density `P` (for spinors that of the charge, from its natural orbitals).
pub fn total_density(o: &Orbitals) -> Matrix {
    match (&o.beta, o.spinors.is_some()) {
        (Some(beta), false) => to_matrix(&(o.alpha.density() + beta.density())),
        _ => to_matrix(&o.alpha.density()),
    }
}

/// The atom of every AO and the number of atoms.
pub fn atoms_of(o: &Orbitals) -> MoptResult<(&[usize], usize)> {
    let atoms = o.atom_of_ao.as_deref().ok_or_else(|| {
        MoptError::unsupported("the orbitals do not say which atom each atomic orbital is on")
    })?;
    Ok((atoms, atoms.iter().max().map_or(0, |m| m + 1)))
}

fn collinear(o: &Orbitals, what: &str) -> MoptResult<[Matrix; 2]> {
    spin_densities(o).ok_or_else(|| {
        MoptError::unsupported(format!(
            "{what}: the orbitals of the generalized reference are two-component spinors; \
             the formulas are given for collinear spins (R, U, RO)"
        ))
    })
}

/// The Loewdin populations (electrons) of the atoms (module documentation).
pub fn lowdin_populations(o: &Orbitals) -> MoptResult<Vec<f64>> {
    let (atoms, count) = atoms_of(o)?;
    let root = overlap_root(o)?;
    let p = formulas::orthogonalized(&root, &total_density(o)).map_err(err)?;
    formulas::loewdin_populations(&p, atoms, count).map_err(err)
}

/// The Mulliken and Loewdin spin populations (`alpha - beta`, electrons) of the atoms;
/// refused for spinors.
pub fn spin_populations(o: &Orbitals) -> MoptResult<(Vec<f64>, Vec<f64>)> {
    let (atoms, count) = atoms_of(o)?;
    let [pa, pb] = collinear(o, "spin populations")?;
    let spin = pa.add(&pb.scaled(-1.0)).map_err(err)?;
    let s = to_matrix(&o.overlap);
    let mulliken = formulas::mulliken_populations(&s, &spin, atoms, count).map_err(err)?;
    let root = overlap_root(o)?;
    let po = formulas::orthogonalized(&root, &spin).map_err(err)?;
    let lowdin = formulas::loewdin_populations(&po, atoms, count).map_err(err)?;
    Ok((mulliken, lowdin))
}

/// The spin densities in the Loewdin basis, `S^1/2 P^s S^1/2`; refused for spinors.
pub fn orthogonal_spin_densities(o: &Orbitals) -> MoptResult<Vec<Matrix>> {
    let densities = collinear(o, "delocalization indices")?;
    let root = overlap_root(o)?;
    densities
        .iter()
        .map(|p| formulas::orthogonalized(&root, p).map_err(err))
        .collect()
}

/// The delocalization indices of all pairs of atoms (localization indices on the diagonal)
/// of the Loewdin atoms (`mopt_descriptors::electronic::delocalization_indices`).
pub fn delocalization_matrix(o: &Orbitals) -> MoptResult<Matrix> {
    let (atoms, count) = atoms_of(o)?;
    let orth = orthogonal_spin_densities(o)?;
    formulas::delocalization_indices(&orth, atoms, count).map_err(err)
}

/// The Mayer and Wiberg bond orders of every pair of atoms where either is at least
/// `threshold` (module documentation); refused for spinors (the formulas here are those of
/// collinear spins).
pub fn bond_orders(o: &Orbitals, threshold: f64) -> MoptResult<Vec<BondOrder>> {
    let (atoms, count) = atoms_of(o)?;
    let densities = collinear(o, "bond orders")?;
    let s = to_matrix(&o.overlap);
    let mayer = formulas::mayer_bond_orders(&s, &densities, atoms, count).map_err(err)?;
    let root = overlap_root(o)?;
    let orth = densities
        .iter()
        .map(|p| formulas::orthogonalized(&root, p).map_err(err))
        .collect::<MoptResult<Vec<_>>>()?;
    let wiberg = formulas::delocalization_indices(&orth, atoms, count).map_err(err)?;
    let mut out = Vec::new();
    for a in 0..count {
        for b in a + 1..count {
            let (m, w) = (mayer.get(a, b), wiberg.get(a, b));
            if m.abs() >= threshold || w.abs() >= threshold {
                out.push(BondOrder {
                    a,
                    b,
                    mayer: m,
                    wiberg: w,
                });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::OrbitalSet;

    /// H2 in a minimal basis of two s functions with overlap `s`: the bonding orbital doubly
    /// occupied gives Mayer and Wiberg bond orders of 1 and one electron on each atom; the
    /// triplet (bonding and antibonding singly occupied, both alpha) bond orders of 0, and a
    /// spin population of one electron on each atom.
    #[test]
    fn h2_has_a_single_bond_and_its_triplet_none() {
        let s: f64 = 0.6;
        let overlap = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { s });
        let g = 1.0 / (2.0 * (1.0 + s)).sqrt();
        let u = 1.0 / (2.0 * (1.0 - s)).sqrt();
        let c = Mat::from_fn(2, 2, |i, k| match (i, k) {
            (_, 0) => g,
            (0, 1) => u,
            _ => -u,
        });
        let closed = Orbitals::new(
            overlap.clone(),
            OrbitalSet::new(c.clone(), vec![-0.6, 0.3], vec![2.0, 0.0]).unwrap(),
            None,
        )
        .unwrap()
        .with_atoms(vec![0, 1])
        .unwrap();
        let bonds = bond_orders(&closed, 0.0).unwrap();
        assert_eq!(bonds.len(), 1);
        assert!((bonds[0].mayer - 1.0).abs() < 1e-12, "{:?}", bonds[0]);
        assert!((bonds[0].wiberg - 1.0).abs() < 1e-12, "{:?}", bonds[0]);
        let n = lowdin_populations(&closed).unwrap();
        assert!((n[0] - 1.0).abs() < 1e-12 && (n[1] - 1.0).abs() < 1e-12);
        let di = delocalization_matrix(&closed).unwrap();
        assert!((di.get(0, 1) - 1.0).abs() < 1e-12 && (di.get(1, 1) - 0.5).abs() < 1e-12);
        let (m, l) = spin_populations(&closed).unwrap();
        assert!(m.iter().chain(&l).all(|x| x.abs() < 1e-12));
        let triplet = Orbitals::new(
            overlap,
            OrbitalSet::new(c.clone(), vec![-0.6, 0.3], vec![1.0, 1.0]).unwrap(),
            Some(OrbitalSet::new(c, vec![-0.6, 0.3], vec![0.0, 0.0]).unwrap()),
        )
        .unwrap()
        .with_atoms(vec![0, 1])
        .unwrap();
        let none = bond_orders(&triplet, 0.0).unwrap();
        assert!(
            none[0].mayer.abs() < 1e-12 && none[0].wiberg.abs() < 1e-12,
            "{none:?}"
        );
        let (m, l) = spin_populations(&triplet).unwrap();
        assert!(
            (m[0] - 1.0).abs() < 1e-12 && (l[1] - 1.0).abs() < 1e-12,
            "{m:?} {l:?}"
        );
    }

    /// The global descriptors and Fukui functions of made-up energies and charges.
    #[test]
    fn conceptual_dft_from_energies_and_charges() {
        let g = GlobalDescriptors::from_energies(-9.5, -10.0, -10.1);
        assert!((g.ionization_potential - 0.5).abs() < 1e-12);
        assert!((g.electron_affinity - 0.1).abs() < 1e-12);
        assert!((g.chemical_potential + 0.3).abs() < 1e-12);
        assert!((g.hardness - 0.4).abs() < 1e-12);
        assert!((g.electrophilicity - 0.09 / 0.8).abs() < 1e-12);
        let f = condensed_fukui(&[0.6, 0.4], &[0.1, -0.1], &[-0.3, -0.7]).unwrap();
        assert!((f[0].plus - 0.4).abs() < 1e-12 && (f[0].minus - 0.5).abs() < 1e-12);
        assert!((f[0].zero - 0.45).abs() < 1e-12 && (f[0].dual + 0.1).abs() < 1e-12);
        // The Fukui functions of all atoms sum to one electron.
        let sum: f64 = f.iter().map(|x| x.plus).sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(condensed_fukui(&[0.0], &[0.0, 0.0], &[0.0, 0.0]).is_err());
    }
}
