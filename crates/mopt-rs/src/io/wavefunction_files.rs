//! The orbitals of a Molden or fchk file written by any program, as the [`Orbitals`] of a
//! structure: for the electronic descriptors of `run_descriptors` from files and for the
//! orbitals that a program run through ASE hands out after every calculation
//! (`-calc_opt orbital_reader=...`).
//!
//! The file is read by `mopt_descriptors::wavefunction` (Molden and fchk; spherical and
//! Cartesian functions in the conventions given there). The overlap of the atomic orbitals is
//! computed from the basis of the file (`mopt_descriptors::gaussian`), so that the charges,
//! bond orders and every other quantity of the orbitals work as with a built-in calculator; the
//! basis goes with the orbitals, so that the moments and the potential at the nuclei are those
//! of the density.
//!
//! **The electrons of the neutral atoms** (the zero of the atomic charges) come from the file:
//! the `Nuclear charges` of an fchk file (the atomic numbers less the electrons of effective
//! core potentials), or the nuclear charges a Molden file writes in its column of atomic numbers
//! (as PySCF does; `mopt_descriptors::wavefunction`). A Molden file without them: its atomic
//! numbers are taken when the electrons of its orbitals are all the electrons of the atoms at the
//! charge of the structure (`sum Z - electrons = charge`); otherwise the charges are refused with
//! that reason
//! ([`Orbitals::reference_unknown`]) and nothing is guessed. The AIM files (wfn, wfx) are not
//! taken here: they have no contracted basis, and charges in their primitives would not be
//! those of the calculation.
//!
//! The atoms of the file must be those of the structure, in the same order and at the same
//! positions (to [`POSITION_TOLERANCE_BOHR`]): a program that turns the molecule into its own
//! orientation (Gaussian without `nosymm`) writes orbitals of another frame. Where the file gives
//! its nuclear charges, its electrons must be those of the structure at its charge (a file of
//! another state, left by an earlier calculation, is refused).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::path::Path;

use faer::Mat;
use mopt_descriptors::gaussian::{integrals, Operator};
use mopt_descriptors::wavefunction::{self as wfn, Format, OrbitalSet as FileSet, Wavefunction};

use crate::domain::{
    structure_hash, AtomId, Element, GaussianBasis, GaussianShell, MolecularSystem, OrbitalSet,
    Orbitals, SpinCharge,
};
use crate::error::{MoptError, MoptResult};

/// The largest difference of a position of the file from that of the structure (Bohr).
pub const POSITION_TOLERANCE_BOHR: f64 = 1e-3;

/// The orbitals of one file with what else it says.
#[derive(Debug, Clone)]
pub struct FileOrbitals {
    /// The orbitals at the structure.
    pub orbitals: Orbitals,
    /// The total energy the file gives (Hartree).
    pub energy: Option<f64>,
    /// The kind of file (`Molden`, `fchk`).
    pub kind: &'static str,
}

/// Whether `path` names a Molden or fchk file (by its extension).
pub fn is_wavefunction_path(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(ext.as_str(), "molden" | "molf" | "fchk" | "fch")
}

/// The first wavefunction of `text`, a Molden or fchk file.
pub fn first_wavefunction(text: &str, what: &str) -> MoptResult<Wavefunction> {
    let frames = wfn::read(text).map_err(|e| MoptError::parse(format!("{what}: {e}")))?;
    let wf = frames
        .into_iter()
        .next()
        .ok_or_else(|| MoptError::parse(format!("{what}: no structure")))?;
    if wf.format == Format::Aim {
        return Err(MoptError::unsupported(format!(
            "{what}: a wfn or wfx file has no contracted basis (give the Molden or fchk file of \
             the calculation)"
        )));
    }
    if wf.alpha.is_empty() {
        return Err(MoptError::parse(format!("{what}: no orbitals")));
    }
    Ok(wf)
}

/// The structure of `wf` with the state `state`, or (where not given) that of the file (fchk:
/// `Charge`, `Multiplicity`; Molden: charge 0 and the multiplicity of its occupations).
pub fn structure_of(
    wf: &Wavefunction,
    charge: Option<i64>,
    multiplicity: Option<i64>,
) -> MoptResult<MolecularSystem> {
    let elements: Vec<Element> = wf
        .atomic_numbers
        .iter()
        .map(|&z| Element::from_atomic_number(z))
        .collect::<MoptResult<_>>()?;
    let (alpha, beta) = spin_electrons(wf);
    let q = charge.or(wf.charge.map(|c| c.round() as i64)).unwrap_or(0);
    let m = multiplicity
        .or(wf.multiplicity.map(|m| m.round() as i64))
        .unwrap_or(((alpha - beta).abs().round() as i64) + 1);
    MolecularSystem::new(
        elements,
        &crate::domain::positions::<crate::domain::Bohr>(&wf.coords_bohr),
        SpinCharge::checked(q, m)?,
        None,
    )
}

/// The electrons of each spin of the orbitals of `wf` (a closed shell: half each).
fn spin_electrons(wf: &Wavefunction) -> (f64, f64) {
    let a: f64 = wf.alpha.occupations.iter().sum();
    match &wf.beta {
        Some(b) => (a, b.occupations.iter().sum()),
        None => {
            // Restricted: doubly occupied orbitals give one electron of each spin.
            let mut alpha = 0.0;
            let mut beta = 0.0;
            for o in &wf.alpha.occupations {
                if *o > 1.0 {
                    alpha += 1.0;
                    beta += o - 1.0;
                } else {
                    alpha += o;
                }
            }
            (alpha, beta)
        }
    }
}

fn set_of(s: &FileSet, n: usize) -> MoptResult<OrbitalSet> {
    let m = s.len();
    let c = Mat::from_fn(n, m, |i, k| {
        s.coefficients[k].get(i).copied().unwrap_or(0.0)
    });
    OrbitalSet::new(c, s.energies.clone(), s.occupations.clone())
}

/// The orbitals of `wf` at the structure `sys` (module documentation); `what` names the file in
/// messages.
pub fn orbitals_of(
    wf: &Wavefunction,
    sys: &MolecularSystem,
    what: &str,
) -> MoptResult<FileOrbitals> {
    let z: Vec<u8> = sys.elements.iter().map(|e| e.atomic_number()).collect();
    if z != wf.atomic_numbers {
        return Err(MoptError::config(format!(
            "{what}: the atoms of the file are not those of the structure ({} atoms, the \
             structure {})",
            wf.atomic_numbers.len(),
            z.len()
        )));
    }
    let worst = (0..sys.n_atoms())
        .map(|a| {
            let p = sys.position(AtomId::new(a)).value();
            (0..3)
                .map(|k| (p[k] - wf.coords_bohr[a][k]).abs())
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max);
    if worst > POSITION_TOLERANCE_BOHR {
        return Err(MoptError::config(format!(
            "{what}: the atoms of the file are {worst:.3e} Bohr from those of the structure (a \
             program that turns the molecule into its own orientation writes the orbitals of \
             another frame: keep the orientation, e.g. nosymm in Gaussian)"
        )));
    }
    let shells = wf.gaussian_shells();
    let s = integrals(&shells, &Operator::Overlap)
        .map_err(|e| MoptError::calc(format!("{what}: the overlap of the basis: {e}")))?
        .into_iter()
        .next()
        .ok_or_else(|| MoptError::calc(format!("{what}: no overlap")))?;
    let n = s.rows;
    let overlap = Mat::from_fn(n, n, |i, j| s.get(i, j));
    let alpha = set_of(&wf.alpha, n)?;
    let beta = wf.beta.as_ref().map(|b| set_of(b, n)).transpose()?;
    let basis = GaussianBasis {
        shells: wf
            .shells
            .iter()
            .map(|s| GaussianShell {
                atom: s.atom,
                l: s.l,
                exponents: s.exponents.clone(),
                coefficients: s.coefficients.clone(),
                cartesian: s.cartesian,
            })
            .collect(),
    };
    let mut o = Orbitals::new(overlap, alpha, beta)?
        .with_atoms(wf.atom_of_ao())?
        .with_basis(basis, structure_hash(sys))?;
    let kind = match wf.format {
        Format::Fchk => "fchk",
        _ => "Molden",
    };
    o.label = Some(format!("{what} ({kind})"));
    let electrons: f64 = wf.electrons(None);
    match &wf.nuclear_charges {
        Some(q) => {
            let want = q.iter().sum::<f64>() - f64::from(sys.spin_charge.charge);
            if (want - electrons).abs() > 1e-6 {
                return Err(MoptError::config(format!(
                    "{what}: its orbitals hold {electrons} electrons, the structure at charge {} \
                     has {want} (a file of another state?)",
                    sys.spin_charge.charge
                )));
            }
            o.reference_electrons = Some(q.clone());
        }
        None => {
            let total: f64 = z.iter().map(|&v| f64::from(v)).sum();
            let charge = f64::from(sys.spin_charge.charge);
            if (total - electrons - charge).abs() < 1e-6 {
                o.reference_electrons = Some(z.iter().map(|&v| f64::from(v)).collect());
            } else {
                o.reference_unknown = Some(format!(
                    "{what} does not say how many electrons the neutral atoms have in its \
                     orbitals: its {electrons} electrons are not all the electrons of the \
                     atoms (atomic numbers {total}) at charge {charge} (effective core \
                     potentials? an fchk file gives the nuclear charges; or give -elec)"
                ));
            }
        }
    }
    Ok(FileOrbitals {
        orbitals: o,
        energy: wf.energy,
        kind,
    })
}

/// The orbitals of the Molden or fchk text `text` at `sys` (the orbital reader of programs run
/// through ASE).
pub fn orbitals_of_text(text: &str, sys: &MolecularSystem, what: &str) -> MoptResult<Orbitals> {
    let wf = first_wavefunction(text, what)?;
    Ok(orbitals_of(&wf, sys, what)?.orbitals)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// H2 at R = 1.4 Bohr, STO-3G, the bonding orbital doubly occupied.
    const H2: &str = "[Molden Format]
[Atoms] AU
H 1 1 0.0 0.0 0.0
H 2 1 0.0 0.0 1.4
[GTO]
1 0
s 3 1.00
 3.42525091 0.15432897
 0.62391373 0.53532814
 0.16885540 0.44463454

2 0
s 3 1.00
 3.42525091 0.15432897
 0.62391373 0.53532814
 0.16885540 0.44463454

[MO]
Ene= -0.578
Spin= Alpha
Occup= 2.0
 1 0.548934
 2 0.548934
Ene= 0.670
Spin= Alpha
Occup= 0.0
 1 1.211463
 2 -1.211463
";

    #[test]
    fn a_molden_file_gives_the_orbitals_of_its_structure() {
        let wf = first_wavefunction(H2, "h2.molden").unwrap();
        let sys = structure_of(&wf, None, None).unwrap();
        assert_eq!(sys.spin_charge, SpinCharge::new(0, 1));
        let f = orbitals_of(&wf, &sys, "h2.molden").unwrap();
        let o = &f.orbitals;
        assert_eq!(o.reference_electrons, Some(vec![1.0, 1.0]));
        assert!(o.reference_unknown.is_none());
        // The orbitals are orthonormal in the overlap of the basis (to the digits of the file).
        let c = &o.alpha.coefficients;
        let s = &o.overlap;
        let mut norm = 0.0;
        for i in 0..2 {
            for j in 0..2 {
                norm += c[(i, 0)] * s[(i, j)] * c[(j, 0)];
            }
        }
        assert!((norm - 1.0).abs() < 1e-5, "{norm}");
        assert_eq!(o.atom_of_ao, Some(vec![0, 1]));
        assert!(o.basis.is_some());
        // As a cation the electrons are not all those of the atoms: refused, not guessed.
        let mut cation = sys.clone();
        cation.spin_charge = SpinCharge::new(1, 2);
        let r = orbitals_of(&wf, &cation, "h2.molden").unwrap();
        assert!(r.orbitals.reference_electrons.is_none());
        assert!(r
            .orbitals
            .reference_unknown
            .as_deref()
            .unwrap()
            .contains("charge 1"));
        // Another structure is refused.
        let moved = sys
            .with_flat_coords_bohr(&faer::Col::from_fn(6, |k| if k == 5 { 1.5 } else { 0.0 }))
            .unwrap();
        assert!(orbitals_of(&wf, &moved, "h2.molden").is_err());
    }
}
