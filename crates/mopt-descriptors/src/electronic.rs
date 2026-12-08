//! Electronic descriptors from plain matrices: the density and overlap of the atomic orbitals
//! (AO), the atom of every AO, one-electron integrals, energies. Nothing here knows a calculator;
//! mopt-rs computes the orbitals and calls these formulas (`analysis::descriptors`,
//! `workflow::descriptors`).
//!
//! `S` is the AO overlap, `P^s` the density of spin `s` (`P^s = C^s n^s C^s^T`; a closed shell has
//! `P^a = P^b = P/2`), `P = sum_s P^s`, and `P'^s = S^1/2 P^s S^1/2` the density in the
//! symmetrically orthogonalized AOs of P.-O. Loewdin (J. Chem. Phys. 1950, 18, 365, DOI:
//! 10.1063/1.1747632), in which every AO belongs to the atom of its AO.
//!
//! - **Populations**: Mulliken (R. S. Mulliken, J. Chem. Phys. 1955, 23, 1833, DOI:
//!   10.1063/1.1740588) `N_A = sum_{mu in A} (P S)_mu,mu`, Loewdin `N_A = sum_{mu in A} P'_mu,mu`;
//!   spin populations the same with `P^a - P^b`.
//! - **Bond orders**: Mayer (I. Mayer, Chem. Phys. Lett. 1983, 97, 270, DOI:
//!   10.1016/0009-2614(83)80005-0; open shells: Int. J. Quantum Chem. 1986, 29, 73) `B_AB = 2
//!   sum_s sum_{mu in A, nu in B} (P^s S)_mu,nu (P^s S)_nu,mu`; Wiberg in the Loewdin basis (K. B.
//!   Wiberg, Tetrahedron 1968, 24, 1083, DOI: 10.1016/0040-4020(68)88057-3) `W_AB = 2 sum_s sum
//!   (P'^s_mu,nu)^2`.
//! - **Delocalization indices** (X. Fradera, M. A. Austen, R. F. W. Bader, J. Phys. Chem. A 1999,
//!   103, 304, DOI: 10.1021/jp983362q) with the atomic overlap matrices of the Loewdin atoms
//!   `S^A_ij = sum_{mu in A} C'_mu,i C'_mu,j` (`C' = S^1/2 C`, the occupied spin orbitals with
//!   their occupations `n_i` as weights, as for a single determinant): `delta(A,B) = 2 sum_s sum_ij
//!   n_i n_j S^A_ij S^B_ji` and the localization index `lambda(A) = sum_s sum_ij n_i n_j S^A_ij
//!   S^A_ji`. In terms of the density this is `2 sum_s sum_{mu in A, nu in B} (P'^s_mu,nu)^2`, the
//!   Wiberg index of the Loewdin basis ([`atomic_overlap_matrices`] gives the matrices; the tests
//!   check that both forms agree).
//! - **Multicentre indices**: Giambiagi's `I_ring(A_1 ... A_n) = 2^(n-1) sum_s sum_{i_1..i_n}
//!   n_i1 ... n_in S^A1_i1i2 S^A2_i2i3 ... S^An_ini1` (M. Giambiagi, M. S. de Giambiagi, C. D. dos
//!   Santos Silva, A. P. de Figueiredo, Phys. Chem. Chem. Phys. 2000, 2, 3381, DOI:
//!   10.1039/B002009P; the factor `2^(n-1) sum_s` makes a closed shell `sum n_i ... S S` with
//!   `n_i = 2`, and `n = 2` the delocalization index), computed as the trace of the product of
//!   the blocks `P'^s_A1A2 P'^s_A2A3 ... P'^s_AnA1`; the MCI of P. Bultinck, R. Ponec, S. Van Damme
//!   (J. Phys. Org. Chem. 2005, 18, 706, DOI: 10.1002/poc.922), `(1/2n) sum` of `I_ring` over all
//!   `n!` orders of the atoms, here the sum over the `(n-1)!/2` distinct cycles (a cycle, turned
//!   or reversed, has the same `I_ring`); the para-delocalization index of a six-membered ring,
//!   the mean of `delta(1,4)`, `delta(2,5)`, `delta(3,6)` (J. Poater, X. Fradera, M. Duran, M.
//!   Sola, Chem. Eur. J. 2003, 9, 400, DOI: 10.1002/chem.200390041); the aromatic fluctuation
//!   index `FLU = (1/n) sum_{A-B} [ (V(B)/V(A))^a (delta(A,B) - delta_ref(A,B)) / delta_ref(A,B)
//!   ]^2` over the bonds of the ring with `V(A) = sum_{B != A} delta(A,B)` and `a = 1` where
//!   `V(B)` is larger than `V(A)`, `-1` otherwise (E. Matito, M. Duran, M. Sola, J. Chem. Phys.
//!   2005, 122, 014109, DOI: 10.1063/1.1824895); the references `delta_ref` are those of the same
//!   method for the bond types (the caller gives them); AV1245 of E. Matito (Phys. Chem. Chem.
//!   Phys. 2016, 18, 11839, DOI: 10.1039/C6CP00636A), the mean of the four-centre electron
//!   sharing indices of the atoms in the positions 1, 2, 4, 5 along the ring taken from every
//!   atom on, each the four-centre MCI divided by 3 (the three orders of four atoms; the
//!   normalization of the code of Matito's group, ESIpy, and of the four-centre ESI of the
//!   paper), times 1000 (the convention of the tables of the paper); and AVmin, 1000 times the
//!   smallest of their absolute values (introduced by I. Casademont-Reig, T. Woller,
//!   J. Contreras-Garcia, M. Alonso, M. Torrent-Sucarrat, E. Matito, Phys. Chem. Chem. Phys.
//!   2018, 20, 2787, DOI: 10.1039/C7CP07581B). The paper defines AV1245 for rings of six atoms
//!   or more (odd rings are underestimated); the four-centre index does not grow with the size
//!   of the ring as the MCI of all its atoms does.
//! - **Moments** about an origin `O`: the dipole `mu = sum_A Z_A (R_A - O) - sum_mu,nu P_mu,nu
//!   <mu|r - O|nu>` and the traceless quadrupole of A. D. Buckingham (Q. Rev. Chem. Soc. 1959, 13,
//!   183, DOI: 10.1039/QR9591300183) `Theta_ab = (3 M_ab - delta_ab tr M) / 2` of the second
//!   moments `M_ab = sum_A Z_A x_a x_b - sum P <x_a x_b>`, with `Z_A` the charges of the cores the
//!   basis does not describe (the atomic numbers for all-electron bases, the valence electrons of
//!   the neutral atoms for valence bases); from point charges alone `mu = sum_A q_A (R_A - O)`,
//!   `M_ab = sum_A q_A x_a x_b`.
//! - **Electrostatic potential at a nucleus** (P. Politzer, R. G. Parr, J. Chem. Phys. 1974, 61,
//!   4258, DOI: 10.1063/1.1681726) `V_A = sum_{B != A} Z_B / R_AB - sum P_mu,nu <mu| 1/|r - R_A| |nu>`, with the electrons
//!   of A itself.
//! - **Conceptual DFT** from the vertical energies `E(N-1)`, `E(N)`, `E(N+1)`: `IP`, `EA`, the
//!   chemical potential `-(IP + EA)/2`, the hardness `IP - EA` (R. G. Parr, W. Yang,
//!   Density-Functional Theory of Atoms and Molecules, 1989; Parr and Pearson 1983 defined half of
//!   it), the electrophilicity `mu^2/(2 eta)` (R. G. Parr, L. v. Szentpaly, S. Liu, J. Am. Chem.
//!   Soc. 1999, 121, 1922); condensed Fukui functions from charges `f+ = q(N) - q(N+1)`, `f- =
//!   q(N-1) - q(N)`, `f0 = (f+ + f-)/2` (W. Yang, W. J. Mortier, J. Am. Chem. Soc. 1986, 108,
//!   5708) and the dual descriptor `f+ - f-` (C. Morell, A. Grand, A. Toro-Labbe, J. Phys. Chem. A
//!   2005, 109, 205).
//!
//! Their coordinate derivatives are not formulas here: the registry marks them as finite
//! differences of whole calculations ([`crate::registry::Derivatives::FiniteDifferences`]).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::error::{DescriptorError, Result};
use crate::matrix::Matrix;

/// The AOs of every atom (`atom_of_ao[mu]` is the atom of AO `mu`).
pub fn aos_of_atoms(atom_of_ao: &[usize], n_atoms: usize) -> Result<Vec<Vec<usize>>> {
    let mut out = vec![Vec::new(); n_atoms];
    for (mu, &a) in atom_of_ao.iter().enumerate() {
        out.get_mut(a)
            .ok_or_else(|| {
                DescriptorError::new(format!(
                    "AO {mu} is on atom {a}, beyond the {n_atoms} atoms"
                ))
            })?
            .push(mu);
    }
    Ok(out)
}

fn square(m: &Matrix, n: usize, what: &str) -> Result<()> {
    if m.rows != n || m.cols != n {
        return Err(DescriptorError::new(format!(
            "{what} is {}x{}, the basis has {n} functions",
            m.rows, m.cols
        )));
    }
    Ok(())
}

/// The density `C diag(occupations) C^T` of the orbitals `c` (AOs by orbitals).
pub fn density(c: &Matrix, occupations: &[f64]) -> Result<Matrix> {
    if occupations.len() != c.cols {
        return Err(DescriptorError::new(format!(
            "{} occupations for {} orbitals",
            occupations.len(),
            c.cols
        )));
    }
    let n = c.rows;
    let mut p = Matrix::zeros(n, n);
    for (k, &w) in occupations.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        for i in 0..n {
            let ci = c.get(i, k) * w;
            if ci == 0.0 {
                continue;
            }
            for j in 0..n {
                p.data[i * n + j] += ci * c.get(j, k);
            }
        }
    }
    Ok(p)
}

/// `S^1/2 P S^1/2`.
pub fn orthogonalized(root: &Matrix, p: &Matrix) -> Result<Matrix> {
    root.mul(p)?.mul(root)
}

/// The Mulliken populations (electrons) of the atoms.
pub fn mulliken_populations(
    s: &Matrix,
    p: &Matrix,
    atom_of_ao: &[usize],
    n_atoms: usize,
) -> Result<Vec<f64>> {
    let n = atom_of_ao.len();
    square(s, n, "the overlap")?;
    square(p, n, "the density")?;
    let mut out = vec![0.0; n_atoms];
    for (mu, &a) in atom_of_ao.iter().enumerate() {
        let mut v = 0.0;
        for nu in 0..n {
            v += p.get(mu, nu) * s.get(nu, mu);
        }
        *out.get_mut(a)
            .ok_or_else(|| DescriptorError::new("an AO beyond the atoms"))? += v;
    }
    Ok(out)
}

/// The Loewdin populations (electrons) of the atoms from the orthogonalized density `p_orth`.
pub fn loewdin_populations(
    p_orth: &Matrix,
    atom_of_ao: &[usize],
    n_atoms: usize,
) -> Result<Vec<f64>> {
    square(p_orth, atom_of_ao.len(), "the density")?;
    let mut out = vec![0.0; n_atoms];
    for (mu, &a) in atom_of_ao.iter().enumerate() {
        *out.get_mut(a)
            .ok_or_else(|| DescriptorError::new("an AO beyond the atoms"))? += p_orth.get(mu, mu);
    }
    Ok(out)
}

/// The Mayer bond orders of every pair of atoms (`n_atoms x n_atoms`, zero diagonal) from the
/// spin densities `spins` (two halves of `P` for a closed shell).
pub fn mayer_bond_orders(
    s: &Matrix,
    spins: &[Matrix],
    atom_of_ao: &[usize],
    n_atoms: usize,
) -> Result<Matrix> {
    let n = atom_of_ao.len();
    square(s, n, "the overlap")?;
    let mut out = Matrix::zeros(n_atoms, n_atoms);
    for p in spins {
        square(p, n, "a spin density")?;
        let ps = p.mul(s)?;
        for (mu, &a) in atom_of_ao.iter().enumerate() {
            for (nu, &b) in atom_of_ao.iter().enumerate() {
                if a != b {
                    let v = out.get(a, b) + 2.0 * ps.get(mu, nu) * ps.get(nu, mu);
                    out.set(a, b, v);
                }
            }
        }
    }
    Ok(out)
}

/// The delocalization indices of every pair of atoms (`n_atoms x n_atoms`), with the
/// localization indices on the diagonal, from the orthogonalized spin densities `spins_orth`
/// (module documentation; off the diagonal also the Wiberg bond orders of the Loewdin basis).
pub fn delocalization_indices(
    spins_orth: &[Matrix],
    atom_of_ao: &[usize],
    n_atoms: usize,
) -> Result<Matrix> {
    let n = atom_of_ao.len();
    let mut out = Matrix::zeros(n_atoms, n_atoms);
    for p in spins_orth {
        square(p, n, "a spin density")?;
        for (mu, &a) in atom_of_ao.iter().enumerate() {
            for (nu, &b) in atom_of_ao.iter().enumerate() {
                let w = if a == b { 1.0 } else { 2.0 };
                let v = out.get(a, b) + w * p.get(mu, nu) * p.get(mu, nu);
                out.set(a, b, v);
            }
        }
    }
    Ok(out)
}

/// The atomic overlap matrices `S^A` (occupied orbitals by occupied orbitals) of the Loewdin
/// atoms for the orbitals `c` with occupations `occupations` (of one spin), weighted by
/// `sqrt(n_i n_j)`: `sqrt(n_i) S^A_ij sqrt(n_j)`. Orbitals with an occupation below `1e-12` are
/// left out.
pub fn atomic_overlap_matrices(
    root: &Matrix,
    c: &Matrix,
    occupations: &[f64],
    atom_of_ao: &[usize],
    n_atoms: usize,
) -> Result<Vec<Matrix>> {
    let co = root.mul(c)?;
    let occ: Vec<usize> = (0..occupations.len())
        .filter(|&k| occupations[k] > 1e-12)
        .collect();
    let aos = aos_of_atoms(atom_of_ao, n_atoms)?;
    Ok(aos
        .iter()
        .map(|mus| {
            Matrix::from_fn(occ.len(), occ.len(), |i, j| {
                let (ki, kj) = (occ[i], occ[j]);
                let s: f64 = mus.iter().map(|&mu| co.get(mu, ki) * co.get(mu, kj)).sum();
                s * (occupations[ki] * occupations[kj]).sqrt()
            })
        })
        .collect())
}

/// The block `P'_AB` (AOs of A by AOs of B).
fn block(p: &Matrix, a: &[usize], b: &[usize]) -> Matrix {
    Matrix::from_fn(a.len(), b.len(), |i, j| p.get(a[i], b[j]))
}

/// `tr(P'_A1A2 P'_A2A3 ... P'_AnA1)` over the cycle `ring`.
fn cyclic_trace(p: &Matrix, aos: &[Vec<usize>], ring: &[usize]) -> Result<f64> {
    let n = ring.len();
    let mut prod = block(p, &aos[ring[0]], &aos[ring[1 % n]]);
    for k in 1..n {
        let next = block(p, &aos[ring[k]], &aos[ring[(k + 1) % n]]);
        prod = prod.mul(&next)?;
    }
    Ok((0..prod.rows.min(prod.cols)).map(|i| prod.get(i, i)).sum())
}

fn check_ring(ring: &[usize], n_atoms: usize, what: &str) -> Result<()> {
    if ring.len() < 2 || ring.iter().any(|&a| a >= n_atoms) {
        return Err(DescriptorError::new(format!(
            "{what}: needs at least two atoms of the molecule"
        )));
    }
    Ok(())
}

/// Giambiagi's `I_ring` of the atoms `ring` in their order from the orthogonalized spin
/// densities (module documentation).
pub fn ring_index(
    spins_orth: &[Matrix],
    atom_of_ao: &[usize],
    n_atoms: usize,
    ring: &[usize],
) -> Result<f64> {
    check_ring(ring, n_atoms, "I_ring")?;
    let aos = aos_of_atoms(atom_of_ao, n_atoms)?;
    let mut sum = 0.0;
    for p in spins_orth {
        square(p, atom_of_ao.len(), "a spin density")?;
        sum += cyclic_trace(p, &aos, ring)?;
    }
    Ok(sum * 2f64.powi(ring.len() as i32 - 1))
}

/// The largest ring of [`mci`] (`(n-1)!/2` cycles; 181440 for ten atoms).
pub const MCI_MAX_ATOMS: usize = 10;

/// The multicentre index of Bultinck, Ponec and Van Damme of the atoms `ring` (module
/// documentation).
pub fn mci(
    spins_orth: &[Matrix],
    atom_of_ao: &[usize],
    n_atoms: usize,
    ring: &[usize],
) -> Result<f64> {
    check_ring(ring, n_atoms, "MCI")?;
    let n = ring.len();
    if n > MCI_MAX_ATOMS {
        return Err(DescriptorError::new(format!(
            "MCI: {n} atoms are too many (at most {MCI_MAX_ATOMS}: the number of orders grows as \
             (n-1)!/2)"
        )));
    }
    let aos = aos_of_atoms(atom_of_ao, n_atoms)?;
    let mut rest: Vec<usize> = ring[1..].to_vec();
    let mut total = 0.0;
    let mut cycles: Vec<Vec<usize>> = Vec::new();
    permutations(&mut rest, 0, &mut |perm| {
        // Each cycle once: the first atom fixed, and of the two directions the one whose
        // second atom comes before its last in the list.
        if perm.len() >= 2 && perm[0] > perm[perm.len() - 1] {
            return;
        }
        let mut cycle = vec![ring[0]];
        cycle.extend_from_slice(perm);
        cycles.push(cycle);
    });
    for cycle in &cycles {
        for p in spins_orth {
            total += cyclic_trace(p, &aos, cycle)?;
        }
    }
    Ok(total * 2f64.powi(n as i32 - 1))
}

/// Call `f` with every permutation of `v[k..]` (the prefix fixed).
fn permutations(v: &mut Vec<usize>, k: usize, f: &mut dyn FnMut(&[usize])) {
    if k + 1 >= v.len() {
        f(v);
        return;
    }
    for i in k..v.len() {
        v.swap(k, i);
        permutations(v, k + 1, f);
        v.swap(k, i);
    }
}

/// AV1245 and AVmin of the ring `ring` (at least six atoms): 1000 times the mean and the
/// smallest absolute value of the four-centre MCI divided by 3 of the atoms
/// `(i, i+1, i+3, i+4)` along the ring (module documentation).
pub fn av1245(
    spins_orth: &[Matrix],
    atom_of_ao: &[usize],
    n_atoms: usize,
    ring: &[usize],
) -> Result<(f64, f64)> {
    let n = ring.len();
    if n < 6 {
        return Err(DescriptorError::new(
            "AV1245 needs a ring of at least six atoms",
        ));
    }
    let mut sum = 0.0;
    let mut smallest = f64::INFINITY;
    for i in 0..n {
        let four = [
            ring[i],
            ring[(i + 1) % n],
            ring[(i + 3) % n],
            ring[(i + 4) % n],
        ];
        let v = mci(spins_orth, atom_of_ao, n_atoms, &four)? / 3.0;
        sum += v;
        smallest = smallest.min(v.abs());
    }
    Ok((1000.0 * sum / n as f64, 1000.0 * smallest))
}

/// The para-delocalization index of the six-membered ring `ring` from the delocalization
/// indices `di`.
pub fn pdi(di: &Matrix, ring: &[usize]) -> Result<f64> {
    if ring.len() != 6 || ring.iter().any(|&a| a >= di.rows) {
        return Err(DescriptorError::new(
            "PDI is defined for six-membered rings",
        ));
    }
    Ok((di.get(ring[0], ring[3]) + di.get(ring[1], ring[4]) + di.get(ring[2], ring[5])) / 3.0)
}

/// The aromatic fluctuation index of `ring` from the delocalization indices `di` (diagonal
/// ignored) and the reference index of every bond `ring[k]-ring[k+1]` (`references[k]`).
pub fn flu(di: &Matrix, ring: &[usize], references: &[f64]) -> Result<f64> {
    let n = ring.len();
    if n < 3 || references.len() != n || ring.iter().any(|&a| a >= di.rows) {
        return Err(DescriptorError::new(
            "FLU needs a ring of at least three atoms and a reference for each of its bonds",
        ));
    }
    let valence =
        |a: usize| -> f64 { (0..di.cols).filter(|&b| b != a).map(|b| di.get(a, b)).sum() };
    let mut sum = 0.0;
    for k in 0..n {
        let (a, b) = (ring[k], ring[(k + 1) % n]);
        let (va, vb) = (valence(a), valence(b));
        let ratio = if vb > va { vb / va } else { va / vb };
        let r = references[k];
        if r.is_nan() || r <= 0.0 {
            return Err(DescriptorError::new(
                "FLU: a reference index is not positive",
            ));
        }
        let t = ratio * (di.get(a, b) - r) / r;
        sum += t * t;
    }
    Ok(sum / n as f64)
}

/// The centre of the charges `z` at `positions` (their mean where they sum to zero).
pub fn charge_centre(z: &[f64], positions: &[[f64; 3]]) -> [f64; 3] {
    let total: f64 = z.iter().sum();
    let mut c = [0.0; 3];
    for (q, p) in z.iter().zip(positions) {
        for k in 0..3 {
            c[k] += if total.abs() > 1e-12 { q * p[k] } else { p[k] };
        }
    }
    let w = if total.abs() > 1e-12 {
        total
    } else {
        positions.len().max(1) as f64
    };
    c.map(|v| v / w)
}

/// The dipole moment (e Bohr) about `origin` from the total density `p`, the dipole integrals
/// `ints` (`<mu| x_k - O_k |nu>` about the same origin) and the core charges `z` at
/// `positions`.
pub fn dipole(
    p: &Matrix,
    ints: &[Matrix; 3],
    z: &[f64],
    positions: &[[f64; 3]],
    origin: [f64; 3],
) -> Result<[f64; 3]> {
    let mut mu = point_charge_dipole(z, positions, origin);
    for (k, d) in ints.iter().enumerate() {
        square(d, p.rows, "a dipole integral")?;
        mu[k] -= p.dot(d);
    }
    Ok(mu)
}

/// The dipole moment (e Bohr) of point charges `q` at `positions` about `origin`.
pub fn point_charge_dipole(q: &[f64], positions: &[[f64; 3]], origin: [f64; 3]) -> [f64; 3] {
    let mut mu = [0.0; 3];
    for (c, r) in q.iter().zip(positions) {
        for k in 0..3 {
            mu[k] += c * (r[k] - origin[k]);
        }
    }
    mu
}

/// The order of the six components `xx, yy, zz, xy, xz, yz`.
pub const QUADRUPOLE_COMPONENTS: [(usize, usize); 6] =
    [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

/// Buckingham's traceless quadrupole `(3 M - tr M) / 2` of the second moments `m` (in the
/// order of [`QUADRUPOLE_COMPONENTS`]).
pub fn traceless(m: [f64; 6]) -> [f64; 6] {
    let tr = m[0] + m[1] + m[2];
    core::array::from_fn(|k| {
        if k < 3 {
            (3.0 * m[k] - tr) / 2.0
        } else {
            1.5 * m[k]
        }
    })
}

/// The second moments of point charges `q` at `positions` about `origin`.
pub fn point_charge_second_moments(
    q: &[f64],
    positions: &[[f64; 3]],
    origin: [f64; 3],
) -> [f64; 6] {
    let mut m = [0.0; 6];
    for (c, r) in q.iter().zip(positions) {
        let d = [r[0] - origin[0], r[1] - origin[1], r[2] - origin[2]];
        for (k, (a, b)) in QUADRUPOLE_COMPONENTS.iter().enumerate() {
            m[k] += c * d[*a] * d[*b];
        }
    }
    m
}

/// The traceless quadrupole (e Bohr^2) about `origin` from the total density `p`, the second
/// moment integrals `ints` (`<mu|(x_a - O_a)(x_b - O_b)|nu>` in the order of
/// [`QUADRUPOLE_COMPONENTS`]) and the core charges `z` at `positions`.
pub fn quadrupole(
    p: &Matrix,
    ints: &[Matrix; 6],
    z: &[f64],
    positions: &[[f64; 3]],
    origin: [f64; 3],
) -> Result<[f64; 6]> {
    let mut m = point_charge_second_moments(z, positions, origin);
    for (k, d) in ints.iter().enumerate() {
        square(d, p.rows, "a second-moment integral")?;
        m[k] -= p.dot(d);
    }
    Ok(traceless(m))
}

/// The electrostatic potential (Hartree/e) at every nucleus from the total density `p`, the
/// integrals `rinv[A] = <mu| 1/|r - R_A| |nu>` and the core charges `z` at `positions`.
pub fn potential_at_nuclei(
    p: &Matrix,
    rinv: &[Matrix],
    z: &[f64],
    positions: &[[f64; 3]],
) -> Result<Vec<f64>> {
    if rinv.len() != positions.len() || z.len() != positions.len() {
        return Err(DescriptorError::new(
            "the potential at the nuclei needs one integral matrix and one charge per atom",
        ));
    }
    let mut out = Vec::with_capacity(positions.len());
    for (a, ra) in positions.iter().enumerate() {
        square(&rinv[a], p.rows, "a potential integral")?;
        let mut v = -p.dot(&rinv[a]);
        for (b, rb) in positions.iter().enumerate() {
            if a != b {
                let d =
                    ((ra[0] - rb[0]).powi(2) + (ra[1] - rb[1]).powi(2) + (ra[2] - rb[2]).powi(2))
                        .sqrt();
                v += z[b] / d;
            }
        }
        out.push(v);
    }
    Ok(out)
}

/// The global descriptors of conceptual DFT (Hartree).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobalDescriptors {
    /// Vertical ionization potential `E(N-1) - E(N)`.
    pub ionization_potential: f64,
    /// Vertical electron affinity `E(N) - E(N+1)`.
    pub electron_affinity: f64,
    /// Chemical potential `-(IP + EA)/2`.
    pub chemical_potential: f64,
    /// Hardness `IP - EA`.
    pub hardness: f64,
    /// Electrophilicity `mu^2 / (2 eta)`.
    pub electrophilicity: f64,
}

impl GlobalDescriptors {
    /// The descriptors from `E(N-1)`, `E(N)`, `E(N+1)` (Hartree).
    pub fn from_energies(minus: f64, neutral: f64, plus: f64) -> Self {
        let ip = minus - neutral;
        let ea = neutral - plus;
        let mu = -0.5 * (ip + ea);
        let eta = ip - ea;
        Self {
            ionization_potential: ip,
            electron_affinity: ea,
            chemical_potential: mu,
            hardness: eta,
            electrophilicity: if eta != 0.0 {
                mu * mu / (2.0 * eta)
            } else {
                f64::NAN
            },
        }
    }
}

/// The condensed Fukui functions and the dual descriptor of one atom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CondensedFukui {
    /// `f+ = q(N) - q(N+1)`.
    pub plus: f64,
    /// `f- = q(N-1) - q(N)`.
    pub minus: f64,
    /// `f0 = (f+ + f-)/2`.
    pub zero: f64,
    /// `f+ - f-`.
    pub dual: f64,
}

/// The condensed Fukui functions of every atom from the atomic charges of the systems with
/// `N - 1`, `N` and `N + 1` electrons.
pub fn condensed_fukui(
    minus: &[f64],
    neutral: &[f64],
    plus: &[f64],
) -> Result<Vec<CondensedFukui>> {
    if minus.len() != neutral.len() || plus.len() != neutral.len() {
        return Err(DescriptorError::new(
            "condensed Fukui functions: charges of different numbers of atoms",
        ));
    }
    Ok(neutral
        .iter()
        .zip(minus.iter().zip(plus))
        .map(|(q, (qm, qp))| {
            let f_plus = q - qp;
            let f_minus = qm - q;
            CondensedFukui {
                plus: f_plus,
                minus: f_minus,
                zero: 0.5 * (f_plus + f_minus),
                dual: f_plus - f_minus,
            }
        })
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::matrix::sqrt_spd;

    /// H2 in a minimal basis: the bonding orbital doubly occupied gives a bond order of one by
    /// every definition, one electron per atom, `delta = 1` and `lambda = 0.5`; I_ring of the two
    /// atoms is the delocalization index.
    #[test]
    fn h2_bond_orders_and_indices() {
        let s = 0.6;
        let overlap = Matrix::from_fn(2, 2, |i, j| if i == j { 1.0 } else { s });
        let g = 1.0 / (2.0 * (1.0 + s)).sqrt();
        let c = Matrix::from_fn(2, 1, |_, _| g);
        let p = density(&c, &[2.0]).unwrap();
        let half = p.scaled(0.5);
        let atoms = [0, 1];
        let root = sqrt_spd(&overlap).unwrap();
        let ho = orthogonalized(&root, &half).unwrap();
        let mayer = mayer_bond_orders(&overlap, &[half.clone(), half.clone()], &atoms, 2).unwrap();
        assert!((mayer.get(0, 1) - 1.0).abs() < 1e-12);
        let di = delocalization_indices(&[ho.clone(), ho.clone()], &atoms, 2).unwrap();
        assert!((di.get(0, 1) - 1.0).abs() < 1e-12 && (di.get(0, 0) - 0.5).abs() < 1e-12);
        let n = mulliken_populations(&overlap, &p, &atoms, 2).unwrap();
        assert!((n[0] - 1.0).abs() < 1e-12);
        let po = orthogonalized(&root, &p).unwrap();
        let l = loewdin_populations(&po, &atoms, 2).unwrap();
        assert!((l[1] - 1.0).abs() < 1e-12);
        let i2 = ring_index(&[ho.clone(), ho.clone()], &atoms, 2, &[0, 1]).unwrap();
        assert!((i2 - di.get(0, 1)).abs() < 1e-12);
        // The atomic overlap matrices give the same index: 2 sum_s sum_ij S^A_ij S^B_ji.
        let aom = atomic_overlap_matrices(&root, &c, &[1.0], &atoms, 2).unwrap();
        let by_aom = 2.0 * 2.0 * aom[0].dot(&aom[1].transpose());
        assert!((by_aom - di.get(0, 1)).abs() < 1e-12);
    }

    /// A Hueckel-like benzene in an orthonormal basis of six p orbitals: the delocalization
    /// indices of ortho, meta and para pairs, PDI, the six-centre index and MCI of the
    /// closed shell, and their agreement with sums over the atomic overlap matrices.
    #[test]
    fn hueckel_benzene_ring_indices() {
        let n = 6;
        // Eigenvectors of the ring: the three bonding ones occupied.
        let mut cols = Vec::new();
        for k in [0usize, 1] {
            for part in 0..2 {
                if k == 0 && part == 1 {
                    continue;
                }
                let v: Vec<f64> = (0..n)
                    .map(|j| {
                        let t = 2.0 * core::f64::consts::PI * (k * j) as f64 / n as f64;
                        if part == 0 {
                            t.cos()
                        } else {
                            t.sin()
                        }
                    })
                    .collect();
                let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                cols.push(v.iter().map(|x| x / norm).collect::<Vec<f64>>());
            }
        }
        assert_eq!(cols.len(), 3);
        let c = Matrix::from_fn(n, 3, |i, k| cols[k][i]);
        let p = density(&c, &[2.0; 3]).unwrap();
        let half = p.scaled(0.5);
        let atoms: Vec<usize> = (0..n).collect();
        let di = delocalization_indices(&[half.clone(), half.clone()], &atoms, n).unwrap();
        // Hueckel benzene: P_12 = 2/3, P_13 = 0, P_14 = -1/3: delta = P^2.
        assert!((di.get(0, 1) - 4.0 / 9.0).abs() < 1e-12);
        assert!(di.get(0, 2).abs() < 1e-12);
        assert!((di.get(0, 3) - 1.0 / 9.0).abs() < 1e-12);
        let ring: Vec<usize> = (0..n).collect();
        assert!((pdi(&di, &ring).unwrap() - 1.0 / 9.0).abs() < 1e-12);
        let i6 = ring_index(&[half.clone(), half.clone()], &atoms, n, &ring).unwrap();
        // tr(P^6 over the cycle) = 2^5 * 2 * (1/3)^6 for P/2 = 1/3 on the bonds: 64/729.
        assert!((i6 - 2.0 * 32.0 / 729.0).abs() < 1e-12, "{i6}");
        let m = mci(&[half.clone(), half], &atoms, n, &ring).unwrap();
        assert!(m > i6, "{m} {i6}");
        // FLU of a ring at its own reference is zero.
        let r = vec![di.get(0, 1); 6];
        assert!(flu(&di, &ring, &r).unwrap().abs() < 1e-14);
        // AV1245: by symmetry all six four-centre indices are equal, so the mean is the
        // smallest; each is a third of the MCI of the atoms 1, 2, 4, 5.
        let spins = [half_orth(&p), half_orth(&p)];
        let (av, min) = av1245(&spins, &atoms, n, &ring).unwrap();
        let one = mci(&spins, &atoms, n, &[0, 1, 3, 4]).unwrap();
        assert!((av - 1000.0 * one / 3.0).abs() < 1e-10 && (min - av.abs()).abs() < 1e-10);
        assert!(av > 0.0, "{av}");
        assert!(av1245(&spins, &atoms, n, &ring[..5]).is_err());
        assert!(pdi(&di, &ring[..5]).is_err());
    }

    /// The spin density of a closed shell in an orthonormal basis.
    fn half_orth(p: &Matrix) -> Matrix {
        p.scaled(0.5)
    }

    #[test]
    fn moments_of_point_charges() {
        let q = [1.0, -1.0];
        let r = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        let mu = point_charge_dipole(&q, &r, [0.0; 3]);
        assert!((mu[2] - 2.0).abs() < 1e-15);
        // A linear quadrupole of +1, -2, +1: Theta_zz = 2, Theta_xx = -1.
        let q = [1.0, -2.0, 1.0];
        let r = [[0.0, 0.0, 1.0], [0.0; 3], [0.0, 0.0, -1.0]];
        let t = traceless(point_charge_second_moments(&q, &r, [0.0; 3]));
        assert!((t[2] - 2.0).abs() < 1e-15 && (t[0] + 1.0).abs() < 1e-15);
        assert!((t[0] + t[1] + t[2]).abs() < 1e-15);
        let c = charge_centre(&[1.0, 1.0], &[[0.0; 3], [2.0, 0.0, 0.0]]);
        assert!((c[0] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn conceptual_dft_from_energies_and_charges() {
        let g = GlobalDescriptors::from_energies(-9.5, -10.0, -10.1);
        assert!((g.ionization_potential - 0.5).abs() < 1e-12);
        assert!((g.hardness - 0.4).abs() < 1e-12);
        assert!((g.electrophilicity - 0.09 / 0.8).abs() < 1e-12);
        let f = condensed_fukui(&[0.6, 0.4], &[0.1, -0.1], &[-0.3, -0.7]).unwrap();
        assert!((f[0].plus - 0.4).abs() < 1e-12 && (f[0].dual + 0.1).abs() < 1e-12);
        assert!(condensed_fukui(&[0.0], &[0.0, 0.0], &[0.0, 0.0]).is_err());
    }
}
