//! The orbitals of a converged g-xTB solution as mopt-rs hands them out
//! ([`crate::domain::Orbitals`]): for R, U and RO real orbitals, for G the complex
//! two-component spinors (with the natural orbitals of the charge density), always with the
//! q-vSZP basis of exactly the structure they were computed at.
//!
//! - **R** and **U**: the canonical orbitals of the SCF (energies, occupations 0..2 or 0..1).
//! - **RO**: the shared orbitals, canonicalized within the closed, the open and the virtual
//!   block by the diagonal blocks of the Guest-Saunders effective Fock matrix, `1/2 (F~^a +
//!   F~^b)` (M. F. Guest, V. R. Saunders, Mol. Phys. 1974, 28, 819; the off-diagonal blocks vanish
//!   at convergence); both spins have these orbitals and energies, the alpha set the closed and
//!   open ones occupied, the beta set the closed ones.
//! - **G**: the spinors (rows alpha AOs then beta AOs), their energies and occupations.
//!
//! **Basis.** The q-vSZP contraction coefficients depend on the effective charge of every atom
//! ([`super::basis`]): two atoms of one element have different contractions, and the basis of
//! one structure is not that of another. The basis handed out is the SCF basis of the
//! structure ([`gaussian_basis`]: per shell the exponents and the coefficients of normalized
//! primitives, `N_c (c0 + c1 q_eff)`, gxtb-rs's Molden coefficients), and the orbitals carry the
//! hash of the structure ([`crate::domain::orbitals::structure_hash`]).
//!
//! **Overlap.** The orbitals are orthonormal in the SCF metric, the overlap itself except where
//! its spectrum is floored ([`super::metric_floor`], two atoms nearly on top of each other).
//! The overlap handed out is always the true overlap of the basis; where the floor acts,
//! `max |C^T S C - 1|` with it is recorded ([`crate::domain::Orbitals::metric_deviation`]).
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.4.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::Mat;

use super::basis::{primitive_norm, BasisLayout, QvszpBasis, Shell};
use super::geometry::GeometryLayer;
use super::integrals;
use super::options::Reference;
use super::scf::{ScfOrbitals, ScfSolution};
use crate::domain::{GaussianBasis, GaussianShell, OrbitalSet, Orbitals, SpinorSet};
use crate::error::{MoptError, MoptResult};
use crate::math::linalg::{mul, symmetric_eigen};

/// The q-vSZP basis `basis` of `layout` as a Gaussian basis (coefficients of normalized
/// primitives: those of the contraction without the primitive norms).
pub fn gaussian_basis(layout: &BasisLayout, basis: &QvszpBasis) -> GaussianBasis {
    GaussianBasis {
        shells: layout
            .shells
            .iter()
            .zip(&basis.shells)
            .map(|(s, c)| GaussianShell {
                atom: s.atom,
                l: c.l,
                exponents: c.exponents.clone(),
                coefficients: c
                    .coefficients
                    .iter()
                    .zip(&c.exponents)
                    .map(|(v, &a)| v / primitive_norm(c.l, a))
                    .collect(),
                cartesian: false,
            })
            .collect(),
    }
}

/// The overlap of the atomic orbitals of `basis` (in its order, [`GaussianBasis`]) at the
/// positions `coords` (Bohr) of its atoms, by the integrals of g-xTB (shells up to f).
pub fn overlap_of(basis: &GaussianBasis, coords: &[[f64; 3]]) -> MoptResult<Mat<f64>> {
    let atoms = coords.len();
    if basis
        .shells
        .iter()
        .any(|s| s.atom >= atoms || s.l > super::basis::MAX_L)
    {
        return Err(MoptError::config(format!(
            "a basis with shells beyond f or on atoms past the {atoms} given"
        )));
    }
    if basis.shells.windows(2).any(|w| w[1].atom < w[0].atom) {
        return Err(MoptError::config(
            "the shells of a basis must come atom by atom",
        ));
    }
    let mut shells = Vec::with_capacity(basis.shells.len());
    let mut atom_shells: Vec<std::ops::Range<usize>> = (0..atoms).map(|_| 0..0).collect();
    let mut atom_aos: Vec<std::ops::Range<usize>> = (0..atoms).map(|_| 0..0).collect();
    let mut ao_shell = Vec::new();
    let mut local = vec![0usize; atoms];
    let mut ao = 0;
    for (k, s) in basis.shells.iter().enumerate() {
        if atom_shells[s.atom].is_empty() {
            atom_shells[s.atom] = k..k;
            atom_aos[s.atom] = ao..ao;
        }
        atom_shells[s.atom].end = k + 1;
        shells.push(Shell {
            atom: s.atom,
            local: local[s.atom],
            l: s.l,
            first_ao: ao,
        });
        local[s.atom] += 1;
        for _ in 0..2 * s.l + 1 {
            ao_shell.push(k);
        }
        ao += 2 * s.l + 1;
        atom_aos[s.atom].end = ao;
    }
    let layout = BasisLayout {
        numbers: vec![1; atoms],
        shells,
        atom_shells,
        atom_aos,
        ao_shell,
    };
    let q = QvszpBasis {
        kind: super::basis::BasisKind::Scf,
        shells: basis
            .shells
            .iter()
            .map(|s| super::basis::Contraction {
                l: s.l,
                exponents: s.exponents.clone(),
                coefficients: s
                    .coefficients
                    .iter()
                    .zip(&s.exponents)
                    .map(|(c, &a)| c * primitive_norm(s.l, a))
                    .collect(),
                d_qeff: vec![0.0; s.exponents.len()],
                d2_qeff: vec![0.0; s.exponents.len()],
            })
            .collect(),
        q_eff: vec![0.0; atoms],
        dqeff_dq: vec![0.0; atoms],
        dqeff_dcn: vec![0.0; atoms],
    };
    integrals::overlap(&layout, &q, coords)
}

/// The true overlap of the SCF basis of `geom` (the layer's metric where no floor acts).
pub fn true_overlap(geom: &GeometryLayer) -> MoptResult<Mat<f64>> {
    match &geom.metric_floor {
        None => Ok(geom.integrals.overlap.clone()),
        Some(_) => integrals::overlap(&geom.layout, &geom.scf_basis, &geom.coords),
    }
}

/// The RO orbitals canonicalized by the diagonal blocks of the Guest-Saunders matrix
/// (module documentation): coefficients and energies.
fn ro_canonical(
    coefficients: &Mat<f64>,
    closed: usize,
    open: usize,
    fock_mo: &[Mat<f64>; 2],
) -> MoptResult<(Mat<f64>, Vec<f64>)> {
    let m = coefficients.ncols();
    let mean = Mat::from_fn(m, m, |i, j| {
        0.25 * (fock_mo[0][(i, j)] + fock_mo[1][(i, j)] + fock_mo[0][(j, i)] + fock_mo[1][(j, i)])
    });
    let mut rotation = Mat::<f64>::zeros(m, m);
    let mut energies = vec![0.0; m];
    for range in [0..closed, closed..closed + open, closed + open..m] {
        let b = range.len();
        if b == 0 {
            continue;
        }
        let first = range.start;
        let block = Mat::from_fn(b, b, |i, j| mean[(first + i, first + j)]);
        let (e, v) = symmetric_eigen(&block)?;
        for k in 0..b {
            energies[first + k] = e[k];
            for i in 0..b {
                rotation[(first + i, first + k)] = v[(i, k)];
            }
        }
    }
    Ok((mul(coefficients.as_ref(), rotation.as_ref()), energies))
}

/// The orbitals of `solution` at the structure of `geom` (module documentation), with the
/// basis and the hash `structure_hash` of the structure.
pub fn orbitals_of_solution(
    geom: &GeometryLayer,
    solution: &ScfSolution,
    structure_hash: u64,
) -> MoptResult<Orbitals> {
    let overlap = true_overlap(geom)?;
    let col = |c: &faer::Col<f64>| (0..c.nrows()).map(|k| c[k]).collect::<Vec<f64>>();
    let orbitals = match &solution.orbitals {
        ScfOrbitals::Restricted {
            coefficients,
            energies,
            occupations,
        } => Orbitals::new(
            overlap,
            OrbitalSet::new(coefficients.clone(), col(energies), occupations.clone())?,
            None,
        )?,
        ScfOrbitals::Unrestricted {
            coefficients,
            energies,
            occupations,
        } => Orbitals::new(
            overlap,
            OrbitalSet::new(
                coefficients[0].clone(),
                col(&energies[0]),
                occupations[0].clone(),
            )?,
            Some(OrbitalSet::new(
                coefficients[1].clone(),
                col(&energies[1]),
                occupations[1].clone(),
            )?),
        )?,
        ScfOrbitals::RestrictedOpen {
            coefficients,
            closed,
            open,
            fock_mo,
        } => {
            let (c, e) = ro_canonical(coefficients, *closed, *open, fock_mo)?;
            let m = c.ncols();
            let filled =
                |k: usize| -> Vec<f64> { (0..m).map(|i| if i < k { 1.0 } else { 0.0 }).collect() };
            Orbitals::new(
                overlap,
                OrbitalSet::new(c.clone(), e.clone(), filled(closed + open))?,
                Some(OrbitalSet::new(c, e, filled(*closed))?),
            )?
        }
        ScfOrbitals::General {
            coefficients,
            energies,
            occupations,
        } => Orbitals::general(
            overlap,
            SpinorSet::new(coefficients.clone(), col(energies), occupations.clone())?,
        )?,
    };
    let mut orbitals = orbitals
        .with_atoms(
            geom.layout
                .ao_shell
                .iter()
                .map(|&s| geom.layout.shells[s].atom)
                .collect(),
        )?
        .with_basis(
            gaussian_basis(&geom.layout, &geom.scf_basis),
            structure_hash,
        )?;
    if geom.metric_floor.is_some() {
        let deviation = orbitals.orthonormality_error(&orbitals.overlap);
        orbitals.metric_deviation = Some(deviation);
    }
    orbitals.label = Some(format!("g-xTB ({})", solution.reference.letter()));
    orbitals.reference_electrons = Some(reference_electrons(geom));
    debug_assert!(matches!(
        (solution.reference, orbitals.spinors.is_some()),
        (Reference::Generalized, true) | (_, false)
    ));
    Ok(orbitals)
}

/// The number of reference valence electrons of every atom (`sum n0` over its shells).
pub fn reference_electrons(geom: &GeometryLayer) -> Vec<f64> {
    geom.layout
        .atom_shells
        .iter()
        .map(|r| r.clone().map(|s| geom.reference_occupations[s]).sum())
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::domain::{
        positions, structure_hash, Angstrom, Element, EvalRequest, MolecularSystem, SpinCharge,
    };
    use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};

    /// Water without symmetry (the two hydrogen atoms have different charges).
    pub(crate) fn water(multiplicity: u32, charge: i32) -> MolecularSystem {
        let o = Element::parse_token("O").unwrap();
        let h = Element::parse_token("H").unwrap();
        MolecularSystem::new(
            vec![o, h, h],
            &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.30, 0.99, 0.05]]),
            SpinCharge {
                charge,
                multiplicity,
            },
            None,
        )
        .unwrap()
    }

    fn coords(sys: &MolecularSystem) -> Vec<[f64; 3]> {
        let x = sys.coords_flat_bohr();
        (0..sys.n_atoms())
            .map(|a| [x[3 * a], x[3 * a + 1], x[3 * a + 2]])
            .collect()
    }

    fn largest_difference(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        worst
    }

    /// R, U, RO and G hand out orbitals orthonormal in the overlap rebuilt from the basis they
    /// carry, with the hash of their structure, the electron count, the frontier energies and
    /// `<S^2>` of the evaluation (RO exactly 3/4); `<S^2>` is not reported again for the same
    /// value.
    #[test]
    fn the_four_references_hand_out_their_orbitals() {
        let registry = CalculatorRegistry::native();
        let mut spins = Vec::new();
        for (name, sys, electrons) in [
            ("rgxtb", water(1, 0), 8.0),
            ("ugxtb", water(2, 1), 7.0),
            ("rogxtb", water(2, 1), 7.0),
            ("ggxtb", water(2, 1), 7.0),
        ] {
            let calc = registry
                .create(name, &CalculatorOptions::default(), &sys)
                .unwrap();
            let out = calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD).unwrap();
            let data = out.orbitals.clone().unwrap();
            let o = calc.orbitals(&sys).unwrap().unwrap();
            assert_eq!(o.structure_hash, Some(structure_hash(&sys)), "{name}");
            assert!(o.metric_deviation.is_none(), "{name}");
            let rebuilt = overlap_of(o.basis.as_ref().unwrap(), &coords(&sys)).unwrap();
            assert!(largest_difference(&rebuilt, &o.overlap) < 1e-12, "{name}");
            assert!(o.orthonormality_error(&o.overlap) < 1e-9, "{name}");
            let count: f64 = match (&o.spinors, &o.beta) {
                (Some(s), _) => s.occupations.iter().sum(),
                (None, Some(b)) => o.alpha.occupations.iter().chain(&b.occupations).sum(),
                (None, None) => o.alpha.occupations.iter().sum(),
            };
            assert!((count - electrons).abs() < 1e-10, "{name}: {count}");
            let populations: f64 = o.mulliken().unwrap().iter().map(|(n, _)| n).sum();
            assert!(
                (populations - electrons).abs() < 1e-9,
                "{name}: {populations}"
            );
            let charge: f64 = data.atomic_charges.as_ref().unwrap().iter().sum();
            assert!(
                (charge - f64::from(sys.spin_charge.charge)).abs() < 1e-8,
                "{name}"
            );
            assert_eq!(
                o.frontier(),
                (data.homo_hartree, data.lumo_hartree),
                "{name}"
            );
            assert!(
                data.homo_hartree.unwrap() < data.lumo_hartree.unwrap(),
                "{name}"
            );
            let s2 = data.spin_square;
            match name {
                "rgxtb" => assert!(s2.is_none()),
                "rogxtb" => assert!((s2.unwrap() - 0.75).abs() < 1e-10, "{s2:?}"),
                _ => assert!(
                    s2.unwrap() > 0.75 - 1e-9 && s2.unwrap() < 0.8,
                    "{name}: {s2:?}"
                ),
            }
            if let Some(spinors) = &o.spinors {
                // The natural orbitals of the charge density hold all electrons.
                let natural: f64 = o.alpha.occupations.iter().sum();
                assert!((natural - electrons).abs() < 1e-10);
                assert_eq!(spinors.coefficients.nrows(), 2 * o.overlap.nrows());
            }
            // The same structure again: the same <S^2> is not reported again.
            let again = calc.evaluate(&sys, &EvalRequest::ENERGY_GRAD).unwrap();
            assert!(again.orbitals.unwrap().spin_square.is_none(), "{name}");
            spins.push((out.energy.value(), o.spin_square()));
        }
        // G at the collinear solution of U: the same <S^2>.
        let ((eu, su), (eg, sg)) = (spins[1], spins[3]);
        if (eu - eg).abs() < 1e-7 {
            assert!((su - sg).abs() < 1e-5, "{su} {sg}");
        }
    }

    /// Molden files of the four references read back: the basis rebuilt from the file gives
    /// the overlap in which the orbitals read are orthonormal (R, U, RO; G: its natural
    /// orbitals), the two hydrogen atoms keep their own contractions, the structure hash comes
    /// back, and the occupations of the natural orbitals of G sum to the electrons; the spinors
    /// of G are in the JSON file beside it.
    #[test]
    fn molden_files_of_the_four_references_read_back() {
        use crate::io::molden::{read_molden, read_molden_file, write_molden};
        let dir = std::env::temp_dir().join(format!("mopt_gxtb_molden_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let registry = CalculatorRegistry::native();
        for (name, sys, electrons) in [
            ("rgxtb", water(1, 0), 8.0),
            ("ugxtb", water(2, 1), 7.0),
            ("rogxtb", water(2, 1), 7.0),
            ("ggxtb", water(2, 1), 7.0),
        ] {
            let calc = registry
                .create(name, &CalculatorOptions::default(), &sys)
                .unwrap();
            let o = calc.orbitals(&sys).unwrap().unwrap();
            let written = write_molden(&dir, name, &sys, Some(&o), None, &[]).unwrap();
            let file = read_molden_file(&written[0]).unwrap();
            assert_eq!(file.structure_hash, Some(structure_hash(&sys)), "{name}");
            let basis = file.basis.as_ref().unwrap();
            // The two hydrogen atoms: the same exponents, their own coefficients.
            let h = |a: usize| -> Vec<f64> {
                basis
                    .shells
                    .iter()
                    .filter(|s| s.atom == a)
                    .flat_map(|s| s.coefficients.clone())
                    .collect()
            };
            let (h1, h2) = (h(1), h(2));
            assert_eq!(h1.len(), h2.len());
            assert!(
                h1.iter().zip(&h2).any(|(x, y)| (x - y).abs() > 1e-4),
                "{name}"
            );
            let s = overlap_of(basis, &file.coords_bohr).unwrap();
            assert!(largest_difference(&s, &o.overlap) < 1e-10, "{name}");
            let n = s.nrows();
            let sets: Vec<Vec<&crate::io::molden::MoldenOrbital>> = [false, true]
                .iter()
                .map(|&beta| file.orbitals.iter().filter(|m| m.beta == beta).collect())
                .filter(|v: &Vec<_>| !v.is_empty())
                .collect();
            let expected_sets = if o.beta.is_some() && o.spinors.is_none() {
                2
            } else {
                1
            };
            assert_eq!(sets.len(), expected_sets, "{name}");
            for set in &sets {
                let c = Mat::from_fn(n, set.len(), |i, k| set[k].coefficients[i]);
                let sc = crate::math::linalg::mul(s.as_ref(), c.as_ref());
                let unit = crate::math::linalg::mul(c.transpose(), sc.as_ref());
                for i in 0..unit.nrows() {
                    for j in 0..unit.ncols() {
                        let target = if i == j { 1.0 } else { 0.0 };
                        assert!((unit[(i, j)] - target).abs() < 1e-9, "{name} {i} {j}");
                    }
                }
            }
            let occupied: f64 = file.orbitals.iter().map(|m| m.occupation).sum();
            assert!((occupied - electrons).abs() < 1e-8, "{name}: {occupied}");
            let spinors = dir.join(format!("{name}_spinors.json"));
            assert_eq!(spinors.exists(), name == "ggxtb");
            if name == "ggxtb" {
                let json = crate::core_infra::json::JsonValue::parse(
                    &std::fs::read_to_string(&spinors).unwrap(),
                )
                .unwrap();
                assert_eq!(
                    json.get("structure_hash").and_then(|v| v.as_str()),
                    Some(format!("{:016x}", structure_hash(&sys)).as_str())
                );
                let columns = json.get("alpha_real").unwrap().as_array().unwrap();
                assert_eq!(columns.len(), 2 * n);
                assert_eq!(columns[0].as_array().unwrap().len(), n);
                assert_eq!(written.len(), 2);
            }
            // The text read again is the same.
            let again = read_molden(&std::fs::read_to_string(&written[0]).unwrap()).unwrap();
            assert_eq!(again, file);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The q-vSZP contractions of the two hydrogen atoms of water without symmetry differ (they
    /// have different charges), and the basis handed out says so.
    #[test]
    fn two_atoms_of_one_element_have_their_own_contractions() {
        let sys = water(1, 0);
        let calc = CalculatorRegistry::native()
            .create("rgxtb", &CalculatorOptions::default(), &sys)
            .unwrap();
        let o = calc.orbitals(&sys).unwrap().unwrap();
        let basis = o.basis.unwrap();
        let of_atom = |a: usize| -> Vec<&GaussianShell> {
            basis.shells.iter().filter(|s| s.atom == a).collect()
        };
        let (h1, h2) = (of_atom(1), of_atom(2));
        assert_eq!(h1.len(), h2.len());
        let mut largest = 0.0_f64;
        for (a, b) in h1.iter().zip(&h2) {
            assert_eq!((a.l, &a.exponents), (b.l, &b.exponents));
            for (x, y) in a.coefficients.iter().zip(&b.coefficients) {
                largest = largest.max((x - y).abs());
            }
        }
        assert!(largest > 1e-4, "{largest}");
    }

    /// Where the spectrum of the overlap is floored, the orbitals are orthonormal in the floored
    /// metric, and the deviation from orthonormality in the true overlap (which they carry) is
    /// recorded.
    #[test]
    fn a_floored_metric_is_measured_with_the_true_overlap() {
        use super::super::functional::Functional;
        use super::super::options::GxtbOptions;
        use super::super::params::GxtbParams;
        use super::super::scf::{self, ElectronCount, Guess, ScfSettings};
        let sys = water(1, 0);
        let params = GxtbParams::get().unwrap();
        let setup = GxtbOptions::parse("rgxtb", &CalculatorOptions::default())
            .unwrap()
            .eeqbc_setup(&sys)
            .unwrap();
        let plain = GeometryLayer::build(params, &sys, &setup).unwrap();
        assert!(plain.metric_floor.is_none());
        let (w, _) = symmetric_eigen(&plain.integrals.overlap).unwrap();
        let tau = w.iter().fold(f64::INFINITY, |m, &v| m.min(v));
        let layer = GeometryLayer::build_with_floor(params, &sys, &setup, tau).unwrap();
        assert!(layer.metric_floor.is_some());
        let electrons =
            ElectronCount::of_structure(params, &layer.layout, sys.spin_charge).unwrap();
        let solution = scf::solve(
            &Functional { geom: &layer },
            Reference::Restricted,
            electrons,
            &ScfSettings::default(),
            Guess::Eeqbc,
            false,
        )
        .unwrap();
        let o = orbitals_of_solution(&layer, &solution, structure_hash(&sys)).unwrap();
        assert!(largest_difference(&o.overlap, &plain.integrals.overlap) < 1e-14);
        let deviation = o.metric_deviation.unwrap();
        assert!(deviation > 1e-6, "{deviation:e}");
        assert!(o.orthonormality_error(&layer.integrals.overlap) < 1e-9);
    }
}
