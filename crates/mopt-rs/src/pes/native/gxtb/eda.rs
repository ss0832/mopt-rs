//! The interaction energy of fragments in the terms of g-xTB.
//!
//! Three states are evaluated with the functional of the whole structure (its geometry, basis
//! and charge model):
//!
//! 1. *frozen*: every fragment has the occupied orbitals of its own SCF, orthonormal within the
//!    fragment, and nothing between the fragments: `P = P_A (+) P_B`;
//! 2. *orthogonal*: the same occupied orbitals in one determinant, `P = C (C^+ S C)^-1 C^+` over
//!    the orbitals of all fragments of a spin (the density depends on their span only);
//! 3. *relaxed*: the SCF of the whole structure.
//!
//! With the fragments alone at the geometry they have in the structure as the start, the
//! interaction energy `E(AB) - E(A) - E(B)` is the sum of the changes from state to state, and
//! every change is a sum over the terms of the energy ([`TermEnergies`]). They are grouped as
//!
//! - electrostatic: the first- to fourth-order charge terms and the multipoles, from the
//!   fragments to the frozen state;
//! - exchange and repulsion: every other term but the dispersion from the fragments to the frozen
//!   state (the repulsion, and what the presence of the other fragment changes in the levels,
//!   the projectors and the basis), and all terms but the dispersion from the frozen to the
//!   orthogonal state;
//! - orbital relaxation (polarization and charge transfer): all terms but the dispersion from the
//!   orthogonal to the relaxed state;
//! - dispersion: both dispersion terms from the fragments to the relaxed state.
//!
//! The sum is the interaction energy to rounding, for every reference (R, U, RO, G). The parts
//! follow the scheme of energy decomposition analyses with an antisymmetrized product of
//! fragment determinants as the intermediate state: K. Kitaura, K. Morokuma, Int. J. Quantum
//! Chem. 1976, 10, 325 (doi:10.1002/qua.560100211); T. Ziegler, A. Rauk, Theor. Chim. Acta 1977,
//! 46, 1 (doi:10.1007/BF02401406). How much each part gets depends on the scheme and here also on
//! how the tight-binding model divides its energy into terms: compare them between similar
//! structures computed the same way, not with those of another scheme.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use faer::{c64, Mat};

use super::calculator::Gxtb;
use super::density::{scf_metric, SpinDensity};
use super::functional::{Functional, TermEnergies};
use super::options::{GxtbOptions, Reference, ReferenceChoice};
use super::scf::{orthonormalized, ScfOrbitals};
use crate::domain::MolecularSystem;
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::pes::fragments::{
    check_fragments, Fragment, InteractionParts, InteractionTerms, StateTerms,
};

/// The terms of the energy of every state of the analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbEda {
    /// The fragments alone.
    pub fragments: Vec<TermEnergies>,
    /// The frozen fragments together.
    pub frozen: TermEnergies,
    /// The fragments in one determinant.
    pub orthogonal: TermEnergies,
    /// The whole structure.
    pub relaxed: TermEnergies,
    /// The Mulliken charges of the fragments in the whole structure less their own charges (e):
    /// the charge that the relaxation moved.
    pub charge_shift: Vec<f64>,
}

fn electrostatic(t: &TermEnergies) -> f64 {
    t.first_order + t.second_order + t.third_order + t.fourth_order + t.aes
}

fn dispersion(t: &TermEnergies) -> f64 {
    t.dispersion_two_body + t.dispersion_three_body
}

impl GxtbEda {
    fn of_fragments(&self, f: impl Fn(&TermEnergies) -> f64) -> f64 {
        self.fragments.iter().map(f).sum()
    }

    /// The parts of the interaction energy.
    pub fn parts(&self) -> InteractionParts {
        let rest = |t: &TermEnergies| t.total() - dispersion(t);
        let electrostatic_part = electrostatic(&self.frozen) - self.of_fragments(electrostatic);
        InteractionParts {
            electrostatic: electrostatic_part,
            exchange_repulsion: rest(&self.orthogonal)
                - self.of_fragments(rest)
                - electrostatic_part,
            orbital: rest(&self.relaxed) - rest(&self.orthogonal),
            dispersion: dispersion(&self.relaxed) - self.of_fragments(dispersion),
        }
    }

    /// In the form every method gives.
    pub fn terms(&self) -> InteractionTerms {
        let named = |state: String, t: &TermEnergies| StateTerms {
            state,
            terms: vec![
                ("increment", t.increment),
                ("h0", t.h0),
                ("anisotropy", t.anisotropy),
                ("acp", t.acp),
                ("first_order_charge", t.first_order),
                ("second_order_charge", t.second_order),
                ("third_order_charge", t.third_order),
                ("fourth_order_charge", t.fourth_order),
                ("multipoles", t.aes),
                ("spin", t.spin),
                ("exchange_mfx", t.mfx),
                ("exchange_bond_order", t.bond_order),
                ("exchange_onsite", t.onsite_exchange),
                ("repulsion", t.repulsion),
                ("dispersion_two_body", t.dispersion_two_body),
                ("dispersion_three_body", t.dispersion_three_body),
                ("entropy", t.entropy),
            ],
        };
        let mut states: Vec<StateTerms> = self
            .fragments
            .iter()
            .enumerate()
            .map(|(k, t)| named(format!("fragment {}", k + 1), t))
            .collect();
        for (name, t) in [
            ("frozen", &self.frozen),
            ("orthogonal", &self.orthogonal),
            ("relaxed", &self.relaxed),
        ] {
            states.push(named(name.to_string(), t));
        }
        InteractionTerms {
            energy: self.relaxed.total(),
            fragments: self.fragments.iter().map(TermEnergies::total).collect(),
            parts: self.parts(),
            charge_shift: self.charge_shift.clone(),
            states,
        }
    }

    /// `E(whole) - sum E(fragment)` (Hartree).
    pub fn interaction(&self) -> f64 {
        self.relaxed.total() - self.of_fragments(TermEnergies::total)
    }
}

/// The occupied orbitals of a determinant as columns: per spin, or as spinors (alpha rows, then
/// beta rows).
enum Occupied {
    Collinear([Mat<c64>; 2]),
    General(Mat<c64>),
}

/// The columns of `c` that `occupations` fills with `full` electrons.
fn filled(c: &Mat<f64>, occupations: &[f64], full: f64) -> MoptResult<Mat<c64>> {
    let k = filled_columns(occupations, full)?;
    Ok(Mat::from_fn(c.nrows(), k.len(), |i, j| {
        c64::new(c[(i, k[j])], 0.0)
    }))
}

fn filled_columns(occupations: &[f64], full: f64) -> MoptResult<Vec<usize>> {
    if occupations.iter().any(|&n| (n * (n - full)).abs() > 1e-8) {
        return Err(MoptError::unsupported(
            "the terms of the interaction energy need orbitals that are filled or empty (no \
             electronic temperature)",
        ));
    }
    Ok((0..occupations.len())
        .filter(|&k| occupations[k] > 0.5 * full)
        .collect())
}

fn occupied(orbitals: &ScfOrbitals, beta: bool) -> MoptResult<Occupied> {
    let first =
        |c: &Mat<f64>, n: usize| Mat::from_fn(c.nrows(), n, |i, j| c64::new(c[(i, j)], 0.0));
    let collinear =
        |a: Mat<c64>, b: Mat<c64>| Occupied::Collinear(if beta { [b, a] } else { [a, b] });
    Ok(match orbitals {
        ScfOrbitals::Restricted {
            coefficients,
            occupations,
            ..
        } => {
            let c = filled(coefficients, occupations, 2.0)?;
            collinear(c.clone(), c)
        }
        ScfOrbitals::Unrestricted {
            coefficients: [a, b],
            occupations: [na, nb],
            ..
        } => collinear(filled(a, na, 1.0)?, filled(b, nb, 1.0)?),
        ScfOrbitals::RestrictedOpen {
            coefficients,
            closed,
            open,
            ..
        } => collinear(
            first(coefficients, closed + open),
            first(coefficients, *closed),
        ),
        ScfOrbitals::General {
            coefficients,
            occupations,
            ..
        } => {
            let k = filled_columns(occupations, 1.0)?;
            let n = coefficients.nrows() / 2;
            // The opposite spin is the time-reversed state, (a, b) -> (-b*, a*).
            Occupied::General(Mat::from_fn(2 * n, k.len(), |i, j| {
                let at = |r: usize| coefficients[(r, k[j])];
                match (beta, i < n) {
                    (false, _) => at(i),
                    (true, true) => {
                        let b = at(n + i);
                        c64::new(-b.re, b.im)
                    }
                    (true, false) => {
                        let a = at(i - n);
                        c64::new(a.re, -a.im)
                    }
                }
            }))
        }
    })
}

/// `c` (rows: the AOs of a fragment, once or twice) with its rows at the AOs `rows` of a structure
/// of `n` AOs.
fn embedded(c: &Mat<c64>, rows: &[usize], n: usize) -> Mat<c64> {
    let blocks = c.nrows() / rows.len().max(1);
    let mut out = Mat::<c64>::zeros(blocks * n, c.ncols());
    for j in 0..c.ncols() {
        for b in 0..blocks {
            for (i, &r) in rows.iter().enumerate() {
                out[(b * n + r, j)] = c[(b * rows.len() + i, j)];
            }
        }
    }
    out
}

/// The columns of all of `parts`.
fn joined(parts: &[&Mat<c64>], rows: usize) -> Mat<c64> {
    let columns: Vec<(usize, usize)> = parts
        .iter()
        .enumerate()
        .flat_map(|(p, c)| (0..c.ncols()).map(move |j| (p, j)))
        .collect();
    Mat::from_fn(rows, columns.len(), |i, j| {
        let (p, k) = columns[j];
        parts[p][(i, k)]
    })
}

/// `C C^+` of orthonormal columns, the block of the rows from `r` and the columns from `s`.
fn block(c: &Mat<c64>, n: usize, r: usize, s: usize) -> Mat<c64> {
    let a = Mat::from_fn(n, c.ncols(), |i, j| c[(r + i, j)]);
    let b = Mat::from_fn(c.ncols(), n, |j, i| {
        let v = c[(s + i, j)];
        c64::new(v.re, -v.im)
    });
    &a * &b
}

/// The density of the determinant of the orthonormal columns.
fn density(o: &Occupied, n: usize) -> SpinDensity {
    let real = |m: Mat<c64>| Mat::from_fn(n, n, |i, j| 0.5 * (m[(i, j)].re + m[(j, i)].re));
    match o {
        Occupied::Collinear([a, b]) => SpinDensity::Collinear {
            alpha: real(block(a, n, 0, 0)),
            beta: real(block(b, n, 0, 0)),
        },
        Occupied::General(c) => SpinDensity::General {
            aa: block(c, n, 0, 0),
            ab: block(c, n, 0, n),
            bb: block(c, n, n, n),
        },
    }
}

fn plus(a: SpinDensity, b: &SpinDensity) -> SpinDensity {
    match (a, b) {
        (
            SpinDensity::Collinear { alpha, beta },
            SpinDensity::Collinear {
                alpha: x, beta: y, ..
            },
        ) => SpinDensity::Collinear {
            alpha: alpha + x,
            beta: beta + y,
        },
        (
            SpinDensity::General { aa, ab, bb },
            SpinDensity::General {
                aa: x,
                ab: y,
                bb: z,
            },
        ) => SpinDensity::General {
            aa: aa + x,
            ab: ab + y,
            bb: bb + z,
        },
        (a, _) => a,
    }
}

/// The options of a fragment: those of the whole, the model substituents renumbered, U for an open
/// shell where the whole is R.
fn fragment_options(whole: &GxtbOptions, fragment: &Fragment) -> MoptResult<GxtbOptions> {
    if whole.fragments.is_some()
        || whole.fragment_charges.is_some()
        || !whole.spin_texture.is_empty()
    {
        return Err(MoptError::unsupported(
            "the terms of the interaction energy with eeqbc_fragments, eeqbc_fragment_charges or \
             spin_texture (they name atoms of the whole structure)",
        ));
    }
    let mut own = whole.clone();
    own.caps = whole.caps.of_atoms(&fragment.atoms)?;
    if own.reference == ReferenceChoice::Fixed(Reference::Restricted)
        && fragment.spin_charge.multiplicity > 1
    {
        own.reference = ReferenceChoice::Fixed(Reference::Unrestricted);
    }
    Ok(own)
}

impl Gxtb {
    /// The energy decomposition of `sys` into `fragments` (module documentation). Every fragment
    /// is computed at the geometry it has in `sys`.
    pub fn decompose(&self, sys: &MolecularSystem, fragments: &[Fragment]) -> MoptResult<GxtbEda> {
        check_fragments(sys, fragments)?;
        let whole = self.solve(sys)?;
        let geom = &whole.geom;
        let n = geom.n_ao();
        let functional = Functional { geom };
        let metric = scf_metric(&geom.integrals.overlap);
        let mut terms = Vec::with_capacity(fragments.len());
        let mut columns: Vec<Occupied> = Vec::with_capacity(fragments.len());
        for (k, f) in fragments.iter().enumerate() {
            let what = || format!("fragment {}", k + 1);
            let part = f.of(sys)?;
            let own = Gxtb::new(fragment_options(self.options(), f)?, &part).context(what())?;
            let s = own.solve(&part).context(what())?;
            terms.push(s.solution.energies);
            let rows: Vec<usize> = f
                .atoms
                .iter()
                .flat_map(|&a| geom.layout.atom_aos[a].clone())
                .collect();
            let place = |c: &Mat<c64>| orthonormalized(&metric, &embedded(c, &rows, n));
            columns.push(match occupied(&s.solution.orbitals, f.beta)? {
                Occupied::Collinear([a, b]) => Occupied::Collinear([place(&a)?, place(&b)?]),
                Occupied::General(c) => Occupied::General(place(&c)?),
            });
        }
        let frozen = columns
            .iter()
            .map(|c| density(c, n))
            .reduce(|a, b| plus(a, &b))
            .ok_or_else(|| MoptError::calc("an energy decomposition without fragments"))?;
        let mut spin = [Vec::new(), Vec::new()];
        let mut spinors = Vec::new();
        for c in &columns {
            match c {
                Occupied::Collinear([a, b]) => {
                    spin[0].push(a);
                    spin[1].push(b);
                }
                Occupied::General(c) => spinors.push(c),
            }
        }
        let together = if spinors.is_empty() {
            Occupied::Collinear([
                orthonormalized(&metric, &joined(&spin[0], n))?,
                orthonormalized(&metric, &joined(&spin[1], n))?,
            ])
        } else {
            Occupied::General(orthonormalized(&metric, &joined(&spinors, 2 * n))?)
        };
        let orthogonal = functional.evaluate(&density(&together, n))?.energies;
        let charges = &whole.solution.evaluation.populations.atomic_charges;
        Ok(GxtbEda {
            fragments: terms,
            frozen: functional.evaluate(&frozen)?.energies,
            orthogonal,
            relaxed: whole.solution.energies,
            charge_shift: fragments
                .iter()
                .map(|f| {
                    f.atoms.iter().map(|&a| charges[a]).sum::<f64>()
                        - f64::from(f.spin_charge.charge)
                })
                .collect(),
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::domain::SpinCharge;
    use crate::pes::registry::CalculatorOptions;

    const KCAL: f64 = 627.509_474;

    fn system(text: &str, charge: i32, multiplicity: u32) -> MolecularSystem {
        let rows: Vec<Vec<&str>> = text
            .split(';')
            .map(|l| l.split_whitespace().collect())
            .collect();
        let bohr = crate::domain::Units::ANGSTROM_TO_BOHR;
        let mut x = faer::Col::<f64>::zeros(3 * rows.len());
        for (i, r) in rows.iter().enumerate() {
            for k in 0..3 {
                x[3 * i + k] = r[k + 1].parse::<f64>().unwrap() * bohr;
            }
        }
        MolecularSystem::from_flat_bohr(
            rows.iter()
                .map(|r| crate::domain::Element::parse_token(r[0]).unwrap())
                .collect(),
            &x,
            SpinCharge {
                charge,
                multiplicity,
            },
            None,
        )
        .unwrap()
    }

    fn part(atoms: &[usize], charge: i32, multiplicity: i32) -> Fragment {
        Fragment {
            atoms: atoms.to_vec(),
            spin_charge: SpinCharge {
                charge,
                multiplicity: multiplicity.unsigned_abs(),
            },
            beta: multiplicity < 0,
        }
    }

    fn eda(head: &str, sys: &MolecularSystem, f: &[Fragment]) -> GxtbEda {
        let o = GxtbOptions::parse(head, &CalculatorOptions::default()).unwrap();
        let g = Gxtb::new(o, sys).unwrap();
        let e = g.decompose(sys, f).unwrap();
        // The parts are the interaction energy.
        assert!((e.parts().total() - e.interaction()).abs() < 1e-10, "{e:?}");
        // The orthogonal state is a trial determinant of the whole: not below the SCF.
        assert!(e.parts().orbital + dispersion(&e.relaxed) - dispersion(&e.orthogonal) < 1e-8);
        e
    }

    const WATERS: &str = "O -1.551007 -0.114520 0.0; H -1.934259 0.762503 0.0; \
        H -0.599677 0.040712 0.0; O 1.350625 0.111469 0.0; H 1.680398 -0.373741 -0.758561; \
        H 1.680398 -0.373741 0.758561";

    #[test]
    fn a_hydrogen_bond_is_electrostatic_with_every_reference() {
        let sys = system(WATERS, 0, 1);
        let f = [part(&[0, 1, 2], 0, 1), part(&[3, 4, 5], 0, 1)];
        let r = eda("rgxtb", &sys, &f);
        let p = r.parts();
        eprintln!(
            "water dimer {:?} kcal/mol",
            [
                p.electrostatic,
                p.exchange_repulsion,
                p.orbital,
                p.dispersion,
                p.total()
            ]
            .map(|x| x * KCAL)
        );
        eprintln!("{r:#?}");
        assert!(p.electrostatic < 0.0 && p.exchange_repulsion > 0.0);
        assert!(p.orbital < 0.0 && p.dispersion < 0.0);
        assert!((-8.0..-3.0).contains(&(p.total() * KCAL)));
        assert!((r.charge_shift[0] + r.charge_shift[1]).abs() < 1e-8);
        for head in ["ugxtb", "rogxtb", "ggxtb"] {
            let q = eda(head, &sys, &f).parts();
            for (a, b) in [
                (q.electrostatic, p.electrostatic),
                (q.exchange_repulsion, p.exchange_repulsion),
                (q.orbital, p.orbital),
                (q.dispersion, p.dispersion),
            ] {
                assert!((a - b).abs() < 1e-7, "{head}: {a} {b}");
            }
        }
    }

    /// The parts do not depend on the order of the fragments or of their atoms.
    #[test]
    fn the_order_of_fragments_and_atoms_does_not_matter() {
        let sys = system(WATERS, 0, 1);
        let a = eda(
            "gxtb",
            &sys,
            &[part(&[0, 1, 2], 0, 1), part(&[3, 4, 5], 0, 1)],
        )
        .parts();
        let b = eda(
            "gxtb",
            &sys,
            &[part(&[5, 3, 4], 0, 1), part(&[2, 0, 1], 0, 1)],
        )
        .parts();
        assert!((a.electrostatic - b.electrostatic).abs() < 1e-8);
        assert!((a.exchange_repulsion - b.exchange_repulsion).abs() < 1e-8);
    }

    #[test]
    fn two_radicals_form_a_bond() {
        let sys = system(
            "C 0 0 0.765; H 1.02 0 1.16; H -0.51 0.883 1.16; H -0.51 -0.883 1.16; \
             C 0 0 -0.765; H -1.02 0 -1.16; H 0.51 0.883 -1.16; H 0.51 -0.883 -1.16",
            0,
            1,
        );
        let f = [part(&[0, 1, 2, 3], 0, 2), part(&[4, 5, 6, 7], 0, -2)];
        let r = eda("gxtb", &sys, &f).parts();
        eprintln!(
            "ethane {:?} kcal/mol",
            [
                r.electrostatic,
                r.exchange_repulsion,
                r.orbital,
                r.dispersion,
                r.total()
            ]
            .map(|x| x * KCAL)
        );
        assert!((-140.0..-85.0).contains(&(r.total() * KCAL)));
        assert!(r.orbital * KCAL < -100.0 && r.exchange_repulsion > 0.0);
        // Two radicals of the same spin have no bond to form: the pair of the triplet repels.
        let mut t = sys.clone();
        t.spin_charge.multiplicity = 3;
        let same = [part(&[0, 1, 2, 3], 0, 2), part(&[4, 5, 6, 7], 0, 2)];
        let u = eda("ugxtb", &t, &same).parts();
        let ro = eda("rogxtb", &t, &same).parts();
        let g = eda("ggxtb", &t, &same).parts();
        assert!(u.exchange_repulsion > r.exchange_repulsion);
        // The states made of the fragments are the same; the SCF of the triplet may find a lower
        // determinant with its spins free to turn.
        assert!(
            (g.electrostatic - u.electrostatic).abs() < 1e-6,
            "{g:?} {u:?}"
        );
        assert!(
            (g.exchange_repulsion - u.exchange_repulsion).abs() < 1e-6,
            "{g:?} {u:?}"
        );
        assert!(g.total() < u.total() + 1e-6, "{g:?} {u:?}");
        assert!((ro.total() - u.total()).abs() < 0.02);
    }

    #[test]
    fn an_ion_and_a_radical_with_water() {
        // Na+ and water; a hydroxyl radical and water.
        let sys = system(
            "Na 0 0 2.25; O 0 0 0; H 0.76 0 -0.59; H -0.76 0 -0.59",
            1,
            1,
        );
        let p = eda("gxtb", &sys, &[part(&[0], 1, 1), part(&[1, 2, 3], 0, 1)]).parts();
        assert!(p.electrostatic < 0.0 && p.electrostatic.abs() > p.dispersion.abs());
        let sys = system(
            "O 0 0 0; H 0 0 0.98; O 0 0 2.85; H 0.76 0 3.44; H -0.76 0 3.44",
            0,
            2,
        );
        let f = [part(&[0, 1], 0, 2), part(&[2, 3, 4], 0, 1)];
        for head in ["ugxtb", "rogxtb", "ggxtb"] {
            let p = eda(head, &sys, &f).parts();
            assert!(
                p.electrostatic < 0.0 && p.exchange_repulsion > 0.0,
                "{head}"
            );
        }
    }

    #[test]
    fn fragments_have_to_be_the_structure() {
        let sys = system(WATERS, 0, 1);
        for (f, why) in [
            (vec![part(&[0, 1, 2], 0, 1)], "two fragments"),
            (vec![part(&[0, 1, 2], 0, 1), part(&[3, 4], 0, 1)], "atom 6"),
            (
                vec![part(&[0, 1, 2], 0, 1), part(&[2, 3, 4, 5], 0, 1)],
                "atom 3",
            ),
            (
                vec![part(&[0, 1, 2], 1, 2), part(&[3, 4, 5], 0, 1)],
                "charge",
            ),
            (
                vec![part(&[0, 1], 0, 2), part(&[2, 3, 4, 5], 0, 2)],
                "negative multiplicity",
            ),
        ] {
            let e = check_fragments(&sys, &f).unwrap_err().to_string();
            assert!(e.contains(why), "{e}");
        }
    }
}
