//! Model ligands: the substituents `R` of a ligand (`PR3`) replaced by one-electron model atoms of
//! g-xTB ([`crate::pes::native::gxtb::caps`]) whose parameters reproduce what the real ligand does
//! to a metal: the energy of its lone pair and its interaction with probes. The bulk of `R` is an
//! ovoid Lennard-Jones potential on every model atom ([`sterics`]; the options `-aerp`, `-aerpv2`).
//!
//! What is here: where the substituents begin ([`find_cuts`]), the model of a structure
//! ([`cut`]), the lone pair among the orbitals ([`lone_pair`]), and the probes with their place on
//! a ligand ([`PROBES`], [`attach`]). The fit is that of `run_biasopt` (its section
//! `model_ligand`), whose species are the ligands and whose parameters are those of the model
//! atoms.
//!
//! Frontier-orbital-consistent quantum capping potentials, whose idea this follows (the
//! coordinating atom stays, its substituents become one-electron centres fitted to the lone
//! pair): Y. Ohnishi, Y. Nakao, H. Sato, S. Sakaki, J. Phys. Chem. A 2008, 112, 1946
//! (doi:10.1021/jp710310s). The model atoms, their parameters and the fit here are those of
//! mopt-rs.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

pub mod sterics;

use faer::Col;

use crate::analysis::geometric_descriptors::is_metal;
use crate::coord::graph::MolecularGraph;
use crate::domain::{Element, MolecularSystem, Orbitals, SpinCharge, Units};
use crate::error::{MoptError, MoptResult};
use crate::parameters::model_hessian::covalent_radius_2009_bohr;
use crate::workflow::explore::identity::DEFAULT_BOND_SCALE;

/// A bond that is cut: the atom that stays, the first atom of the substituent, and all atoms of
/// the substituent (0-based).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cut {
    /// The atom that stays.
    pub kept: usize,
    /// The first atom of the substituent.
    pub first: usize,
    /// The atoms of the substituent, with the first.
    pub group: Vec<usize>,
}

/// The atoms reached from `first` without passing `kept`.
fn beyond(graph: &MolecularGraph, kept: usize, first: usize) -> Vec<usize> {
    let mut seen = vec![false; graph.n_atoms()];
    seen[kept] = true;
    seen[first] = true;
    let mut out = vec![first];
    let mut next = 0;
    while next < out.len() {
        for &j in graph.neighbors(out[next]) {
            if !seen[j] {
                seen[j] = true;
                out.push(j);
            }
        }
        next += 1;
    }
    out.sort_unstable();
    out
}

/// The cut of the bond between `kept` and `first`; refused where it lies in a ring or where the
/// substituent has a metal.
fn cut_at(graph: &MolecularGraph, kept: usize, first: usize) -> MoptResult<Cut> {
    let bond = format!("the bond {}-{}", kept + 1, first + 1);
    if kept >= graph.n_atoms() || first >= graph.n_atoms() || !graph.bonded(kept, first) {
        return Err(MoptError::config(format!("{bond} to be cut is no bond")));
    }
    let group = beyond(graph, kept, first);
    if graph
        .neighbors(kept)
        .iter()
        .any(|&j| j != first && group.contains(&j))
    {
        return Err(MoptError::config(format!(
            "{bond} is in a ring: the substituent holds atom {} at another place as well",
            kept + 1
        )));
    }
    if let Some(m) = group.iter().find(|&&a| is_metal(graph.atomic_numbers()[a])) {
        return Err(MoptError::config(format!(
            "{bond}: the metal atom {} is beyond it",
            m + 1
        )));
    }
    Ok(Cut { kept, first, group })
}

/// The cuts of `sys`: at the bonds `given` (the atom that stays first), or without them at every
/// bond of the `donors` to a substituent that is not a hydrogen atom and holds no metal and no
/// other donor.
pub fn find_cuts(
    sys: &MolecularSystem,
    donors: &[usize],
    given: &[[usize; 2]],
) -> MoptResult<Vec<Cut>> {
    let graph = MolecularGraph::from_system(sys, DEFAULT_BOND_SCALE);
    let mut out = Vec::new();
    if given.is_empty() {
        for &d in donors {
            if d >= sys.n_atoms() {
                return Err(MoptError::config(format!("there is no atom {}", d + 1)));
            }
            for &j in graph.neighbors(d) {
                let z = graph.atomic_numbers()[j];
                if z == 1 || is_metal(z) {
                    continue;
                }
                let group = beyond(&graph, d, j);
                let held = |a: &usize| is_metal(graph.atomic_numbers()[*a]) || donors.contains(a);
                if !group.iter().any(held) {
                    out.push(cut_at(&graph, d, j)?);
                }
            }
        }
    } else {
        for &[kept, first] in given {
            out.push(cut_at(&graph, kept, first)?);
        }
    }
    if out.is_empty() {
        return Err(MoptError::config(
            "no substituent to replace was found: give the bonds to cut",
        ));
    }
    for (i, a) in out.iter().enumerate() {
        for b in &out[i + 1..] {
            if a.group.iter().any(|x| b.group.contains(x) || *x == b.kept) {
                return Err(MoptError::config(format!(
                    "the substituents at {}-{} and {}-{} share atoms",
                    a.kept + 1,
                    a.first + 1,
                    b.kept + 1,
                    b.first + 1
                )));
            }
        }
    }
    Ok(out)
}

/// The usual distance of a model atom from the atom `el` that it is bonded to (Bohr): the sum of
/// the covalent radii with hydrogen (P 1.42 Angstrom).
pub fn usual_distance(el: Element) -> f64 {
    let hydrogen = Element::from_atomic_number(1).map_or(0.6, covalent_radius_2009_bohr);
    covalent_radius_2009_bohr(el) + hydrogen
}

/// A structure whose substituents are model atoms.
#[derive(Debug, Clone)]
pub struct Model {
    /// The structure; the model atoms are hydrogen atoms behind the atoms that stay, in the order
    /// of the cuts.
    pub system: MolecularSystem,
    /// The atom of the real structure of every atom that stays.
    pub kept: Vec<usize>,
    /// The model atoms.
    pub caps: Vec<usize>,
}

impl Model {
    /// Where the atom `a` of the real structure is in the model.
    pub fn atom(&self, a: usize) -> Option<usize> {
        self.kept.iter().position(|&k| k == a)
    }
}

/// The model of `sys` with a model atom in the place of every substituent of `cuts`, on the bond
/// that is cut at `distance` (Bohr; `None`: [`usual_distance`]). Charge and multiplicity stay: a
/// substituent and a model atom both give one electron to the bond.
pub fn cut(sys: &MolecularSystem, cuts: &[Cut], distance: Option<f64>) -> MoptResult<Model> {
    let gone: Vec<usize> = cuts.iter().flat_map(|c| c.group.iter().copied()).collect();
    let kept: Vec<usize> = (0..sys.n_atoms()).filter(|a| !gone.contains(a)).collect();
    let x = sys.coords_flat_bohr();
    let at = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
    let mut elements: Vec<Element> = kept.iter().map(|&a| sys.elements[a]).collect();
    let mut flat: Vec<f64> = kept.iter().flat_map(|&a| at(a)).collect();
    let mut caps = Vec::new();
    for c in cuts {
        let (o, r) = (at(c.kept), at(c.first));
        let u = unit([r[0] - o[0], r[1] - o[1], r[2] - o[2]])?;
        let d = distance.unwrap_or_else(|| usual_distance(sys.elements[c.kept]));
        caps.push(elements.len());
        elements.push(Element::from_atomic_number(1)?);
        flat.extend((0..3).map(|k| o[k] + d * u[k]));
    }
    Ok(Model {
        system: MolecularSystem::from_flat_bohr(
            elements,
            &Col::from_fn(flat.len(), |i| flat[i]),
            sys.spin_charge,
            sys.cell.clone(),
        )?,
        kept,
        caps,
    })
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: [f64; 3]) -> MoptResult<[f64; 3]> {
    let n = dot(a, a).sqrt();
    if n > 1e-8 {
        Ok(a.map(|v| v / n))
    } else {
        Err(MoptError::coord("two atoms are at the same place"))
    }
}

/// How far below the highest occupied orbital (Hartree) the lone pair is looked for: 3.5 eV.
const LONE_PAIR_WINDOW: f64 = 0.13;

/// The lone pair of the atom `donor`: of the occupied orbitals within 3.5 eV of the highest one,
/// that with the largest population on the atom (the orbitals of the alpha spin of an open shell).
pub fn lone_pair(orbitals: &Orbitals, donor: usize) -> MoptResult<usize> {
    let atoms = orbitals.atom_of_ao.as_ref().ok_or_else(|| {
        MoptError::unsupported("the lone pair: the calculator does not say whose its orbitals are")
    })?;
    if orbitals.spinors.is_some() {
        return Err(MoptError::unsupported(
            "the lone pair of a generalized (non-collinear) solution",
        ));
    }
    let set = &orbitals.alpha;
    let occupied: Vec<usize> = (0..set.energies.len())
        .filter(|&k| set.occupations[k] > 0.5)
        .collect();
    let top = occupied
        .iter()
        .map(|&k| set.energies[k])
        .fold(f64::NEG_INFINITY, f64::max);
    let c = &set.coefficients;
    let sc = &orbitals.overlap * c;
    let on = |k: usize| -> f64 {
        (0..c.nrows())
            .filter(|&m| atoms[m] == donor)
            .map(|m| c[(m, k)] * sc[(m, k)])
            .sum()
    };
    occupied
        .into_iter()
        .filter(|&k| set.energies[k] > top - LONE_PAIR_WINDOW)
        .max_by(|&a, &b| on(a).total_cmp(&on(b)))
        .ok_or_else(|| MoptError::calc("the lone pair: there are no occupied orbitals"))
}

/// A probe: its name and its atoms (element, Angstrom); the first one binds the ligand at the
/// origin, and the others point away from it (positive z).
pub type Probe = (&'static str, &'static [(&'static str, [f64; 3])]);

/// The probes that are built in: a sigma acceptor with hardly any backbonding (AuCl), two that
/// give electrons back (Ni(CO)3 against other acceptors, Pd(0) without any), and a Lewis acid of
/// the main group (BH3). The last two have a substituent beside other ligands: the square plane of
/// RhCl(CO)2, and the same with a vacant site (RhCl(CO)), which C-H bonds of the ligand may fill.
/// All are closed shells without charge.
pub const PROBES: [Probe; 6] = [
    ("AuCl", &[("Au", [0.0; 3]), ("Cl", [0.0, 0.0, 2.25])]),
    (
        "NiCO3",
        &[
            ("Ni", [0.0; 3]),
            ("C", [1.739, 0.0, 0.466]),
            ("C", [-0.8695, 1.506, 0.466]),
            ("C", [-0.8695, -1.506, 0.466]),
            ("O", [2.849, 0.0, 0.763]),
            ("O", [-1.4245, 2.4673, 0.763]),
            ("O", [-1.4245, -2.4673, 0.763]),
        ],
    ),
    ("Pd", &[("Pd", [0.0; 3])]),
    (
        "BH3",
        &[
            ("B", [0.0; 3]),
            ("H", [1.14, 0.0, 0.35]),
            ("H", [-0.57, 0.9873, 0.35]),
            ("H", [-0.57, -0.9873, 0.35]),
        ],
    ),
    (
        "RhClCO2",
        &[
            ("Rh", [0.0; 3]),
            ("Cl", [-2.35, 0.0, 0.0]),
            ("C", [1.84, 0.0, 0.0]),
            ("O", [2.98, 0.0, 0.0]),
            ("C", [0.0, 0.0, 1.88]),
            ("O", [0.0, 0.0, 3.02]),
        ],
    ),
    (
        "RhClCO",
        &[
            ("Rh", [0.0; 3]),
            ("Cl", [-2.35, 0.0, 0.0]),
            ("C", [0.0, 0.0, 1.85]),
            ("O", [0.0, 0.0, 3.0]),
        ],
    ),
];

/// The probes of [`PROBES`] for the bulk of a ligand; the electronic parameters are not fitted to
/// them.
pub const BULK_PROBES: [&str; 2] = ["RhClCO2", "RhClCO"];

/// The probe of [`BULK_PROBES`] with a vacant site.
pub const VACANT_PROBE: &str = "RhClCO";

/// The name of the probe with two of the ligands side by side ([`side_by_side`]).
pub const PAIR_PROBE: &str = "PdCl2L";

/// cis-PdCl2 with two times `ligand`, bound by its atom `donor`: the atoms of the first ligand, of
/// the second one, and Pd, Cl, Cl. Both are turned about their bonds to where the nearest atoms of
/// different parts are farthest apart.
pub fn side_by_side(ligand: &MolecularSystem, donor: usize) -> MoptResult<MolecularSystem> {
    if donor >= ligand.n_atoms() {
        return Err(MoptError::config(format!("there is no atom {}", donor + 1)));
    }
    let n = ligand.n_atoms();
    let (pd, cl) = (Element::parse_token("Pd")?, Element::parse_token("Cl")?);
    let bond = covalent_radius_2009_bohr(ligand.elements[donor]) + covalent_radius_2009_bohr(pd);
    let far = 2.35 * Units::ANGSTROM_TO_BOHR;
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let own_z = free_direction(ligand, donor)?;
    let own_u = unit(perpendicular(own_z))?;
    let own_v = cross(own_z, own_u);
    let x = ligand.coords_flat_bohr();
    const TURNS: usize = 24;
    // The ligand on the side `s` of the plane, turned by `k` steps.
    let place = |s: f64, k: usize| -> Vec<[f64; 3]> {
        let from_metal = [h, s * h, 0.0];
        let z = from_metal.map(|v| -v);
        let (u, v) = ([0.0, 0.0, 1.0], cross(z, [0.0, 0.0, 1.0]));
        let (sin, cos) = (2.0 * std::f64::consts::PI * k as f64 / TURNS as f64).sin_cos();
        (0..n)
            .map(|a| {
                let d = [0, 1, 2].map(|q| x[3 * a + q] - x[3 * donor + q]);
                let (p, q, r) = (dot(d, own_u), dot(d, own_v), dot(d, own_z));
                let (p, q) = (cos * p - sin * q, sin * p + cos * q);
                [0, 1, 2].map(|c| bond * from_metal[c] + p * u[c] + q * v[c] + r * z[c])
            })
            .collect()
    };
    let rest = [
        [0.0; 3],
        [-far * h, far * h, 0.0],
        [-far * h, -far * h, 0.0],
    ];
    let nearest = |a: &[[f64; 3]], b: &[[f64; 3]]| -> f64 {
        let mut least = f64::INFINITY;
        for (i, p) in a.iter().enumerate() {
            for q in b {
                if i != donor {
                    let d = [0, 1, 2].map(|k| p[k] - q[k]);
                    least = least.min(dot(d, d));
                }
            }
        }
        least
    };
    let first: Vec<_> = (0..TURNS).map(|k| place(1.0, k)).collect();
    let second: Vec<_> = (0..TURNS).map(|k| place(-1.0, k)).collect();
    let mut best = (f64::NEG_INFINITY, 0, 0);
    for (i, a) in first.iter().enumerate() {
        for (j, b) in second.iter().enumerate() {
            let room = nearest(a, b).min(nearest(a, &rest)).min(nearest(b, &rest));
            if room > best.0 {
                best = (room, i, j);
            }
        }
    }
    let elements: Vec<Element> = ligand
        .elements
        .iter()
        .chain(&ligand.elements)
        .copied()
        .chain([pd, cl, cl])
        .collect();
    let flat: Vec<f64> = first[best.1]
        .iter()
        .chain(&second[best.2])
        .chain(&rest)
        .flatten()
        .copied()
        .collect();
    MolecularSystem::from_flat_bohr(
        elements,
        &Col::from_fn(flat.len(), |i| flat[i]),
        SpinCharge {
            charge: 2 * ligand.spin_charge.charge,
            ..SpinCharge::default()
        },
        None,
    )
}

/// The probe called `name`.
pub fn probe(name: &str) -> MoptResult<Probe> {
    PROBES
        .into_iter()
        .find(|p| p.0.eq_ignore_ascii_case(name.trim()))
        .ok_or_else(|| {
            MoptError::config(format!(
                "there is no probe '{name}' ({})",
                PROBES.map(|p| p.0).join(", ")
            ))
        })
}

/// The direction of the lone pair of the atom `donor` of `ligand`: opposite to its bonds, or
/// normal to them where they cancel (a planar donor).
pub fn free_direction(ligand: &MolecularSystem, donor: usize) -> MoptResult<[f64; 3]> {
    let graph = MolecularGraph::from_system(ligand, DEFAULT_BOND_SCALE);
    let x = ligand.coords_flat_bohr();
    let mut bonds = Vec::new();
    for &j in graph.neighbors(donor) {
        bonds.push(unit([0, 1, 2].map(|k| x[3 * j + k] - x[3 * donor + k]))?);
    }
    let sum = [0, 1, 2].map(|k| -bonds.iter().map(|b| b[k]).sum::<f64>());
    if dot(sum, sum) > 0.02 {
        return unit(sum);
    }
    match bonds.as_slice() {
        [a, b, ..] if dot(cross(*a, *b), cross(*a, *b)) > 1e-3 => unit(cross(*a, *b)),
        [a, ..] => unit(perpendicular(*a)),
        [] => Ok([0.0, 0.0, 1.0]),
    }
}

/// A vector normal to `a`.
fn perpendicular(a: [f64; 3]) -> [f64; 3] {
    let k = (0..3)
        .min_by(|&i, &j| a[i].abs().total_cmp(&a[j].abs()))
        .unwrap_or(0);
    cross(a, std::array::from_fn(|i| f64::from(u8::from(i == k))))
}

/// `ligand` with `probe` on its atom `donor`, the atoms of the ligand first: the binding atom on
/// the lone pair at the sum of the covalent radii, turned about that axis to where its atoms are
/// farthest from the ligand.
pub fn attach(
    ligand: &MolecularSystem,
    donor: usize,
    probe: &Probe,
) -> MoptResult<MolecularSystem> {
    if donor >= ligand.n_atoms() {
        return Err(MoptError::config(format!("there is no atom {}", donor + 1)));
    }
    let z = free_direction(ligand, donor)?;
    let u = unit(perpendicular(z))?;
    let v = cross(z, u);
    let x = ligand.coords_flat_bohr();
    let elements: Vec<Element> = probe
        .1
        .iter()
        .map(|(e, _)| Element::parse_token(e))
        .collect::<MoptResult<_>>()?;
    let bond = covalent_radius_2009_bohr(ligand.elements[donor])
        + elements
            .first()
            .map_or(0.0, |e| covalent_radius_2009_bohr(*e));
    let origin = [0, 1, 2].map(|k| x[3 * donor + k] + bond * z[k]);
    let place = |turn: f64| -> Vec<[f64; 3]> {
        let (s, c) = turn.sin_cos();
        probe
            .1
            .iter()
            .map(|(_, p)| {
                let p = p.map(|q| q * Units::ANGSTROM_TO_BOHR);
                let (a, b) = (c * p[0] - s * p[1], s * p[0] + c * p[1]);
                [0, 1, 2].map(|k| origin[k] + a * u[k] + b * v[k] + p[2] * z[k])
            })
            .collect()
    };
    let room = |atoms: &[[f64; 3]]| -> f64 {
        let mut least = f64::INFINITY;
        for p in atoms.iter().skip(1) {
            for a in 0..ligand.n_atoms() {
                let d = [0, 1, 2].map(|k| p[k] - x[3 * a + k]);
                least = least.min(dot(d, d));
            }
        }
        least
    };
    let best = (0..24)
        .map(|k| place(2.0 * std::f64::consts::PI * f64::from(k) / 24.0))
        .max_by(|a, b| room(a).total_cmp(&room(b)))
        .unwrap_or_default();
    let mut all = ligand.elements.clone();
    all.extend(elements);
    let flat: Vec<f64> = x
        .iter()
        .copied()
        .chain(best.into_iter().flatten())
        .collect();
    MolecularSystem::from_flat_bohr(
        all,
        &Col::from_fn(flat.len(), |i| flat[i]),
        ligand.spin_charge,
        None,
    )
}

/// The atoms `atoms` of `sys` with the charge and multiplicity `state`.
pub fn part(
    sys: &MolecularSystem,
    atoms: std::ops::Range<usize>,
    state: SpinCharge,
) -> MoptResult<MolecularSystem> {
    let atoms: Vec<_> = atoms.map(crate::domain::AtomId::new).collect();
    sys.subsystem(&atoms, state)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// PMe2H with its hydrogen atoms, in Angstrom.
    fn dimethylphosphine() -> MolecularSystem {
        system(&[
            ("P", [0.0, 0.0, 0.0]),
            ("H", [0.0, 1.2, -0.75]),
            ("C", [1.45, -0.8, -0.75]),
            ("H", [2.3, -0.2, -0.45]),
            ("H", [1.6, -1.8, -0.4]),
            ("H", [1.35, -0.85, -1.84]),
            ("C", [-1.45, -0.8, -0.75]),
            ("H", [-2.3, -0.2, -0.45]),
            ("H", [-1.6, -1.8, -0.4]),
            ("H", [-1.35, -0.85, -1.84]),
        ])
    }

    fn system(atoms: &[(&str, [f64; 3])]) -> MolecularSystem {
        let flat: Vec<f64> = atoms
            .iter()
            .flat_map(|a| a.1.map(|v| v * Units::ANGSTROM_TO_BOHR))
            .collect();
        MolecularSystem::from_flat_bohr(
            atoms
                .iter()
                .map(|a| Element::parse_token(a.0).unwrap())
                .collect(),
            &Col::from_fn(flat.len(), |i| flat[i]),
            SpinCharge::default(),
            None,
        )
        .unwrap()
    }

    #[test]
    fn substituents_are_found_and_replaced() {
        let sys = dimethylphosphine();
        let cuts = find_cuts(&sys, &[0], &[]).unwrap();
        assert_eq!(cuts.len(), 2);
        assert_eq!(cuts[0].group, [2, 3, 4, 5]);
        assert_eq!(cuts[1].group, [6, 7, 8, 9]);
        let model = cut(&sys, &cuts, Some(2.0)).unwrap();
        assert_eq!(model.system.n_atoms(), 4);
        assert_eq!(model.kept, [0, 1]);
        assert_eq!(model.caps, [2, 3]);
        assert_eq!((model.atom(1), model.atom(5)), (Some(1), None));
        let x = model.system.coords_flat_bohr();
        for &c in &model.caps {
            let r = (0..3).map(|k| x[3 * c + k].powi(2)).sum::<f64>().sqrt();
            assert!((r - 2.0).abs() < 1e-12);
        }
        // The same at the bonds given; the usual distance at phosphorus.
        let given = find_cuts(&sys, &[], &[[0, 2]]).unwrap();
        assert_eq!(given, cuts[..1]);
        let p = usual_distance(sys.elements[0]) * Units::BOHR_TO_ANGSTROM;
        assert!((p - 1.42).abs() < 0.03, "{p}");
    }

    #[test]
    fn two_ligands_are_put_side_by_side() {
        let ligand = dimethylphosphine();
        let donor = ligand
            .elements
            .iter()
            .position(|e| e.symbol() == "P")
            .unwrap();
        let n = ligand.n_atoms();
        let all = side_by_side(&ligand, donor).unwrap();
        assert_eq!(all.n_atoms(), 2 * n + 3);
        let x = all.coords_flat_bohr();
        let d = |a: usize, b: usize| -> f64 {
            (0..3)
                .map(|k| (x[3 * a + k] - x[3 * b + k]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let y = ligand.coords_flat_bohr();
        // Both are rigid copies, their donors bind the metal, and no atoms overlap.
        for a in 0..n {
            for b in 0..a {
                let own = (0..3)
                    .map(|k| (y[3 * a + k] - y[3 * b + k]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!((d(a, b) - own).abs() < 1e-9 && (d(n + a, n + b) - own).abs() < 1e-9);
            }
            for b in 0..n {
                assert!(d(a, n + b) > 3.0, "{a} {b} {}", d(a, n + b));
            }
        }
        assert!((d(donor, 2 * n) - d(n + donor, 2 * n)).abs() < 1e-9 && d(donor, 2 * n) < 4.9);
    }

    #[test]
    fn a_ring_and_a_bond_that_is_none_are_refused() {
        // Phosphirane: the substituent comes back to phosphorus.
        let ring = system(&[
            ("P", [0.0, 0.0, 0.0]),
            ("C", [1.65, 0.75, 0.0]),
            ("C", [1.65, -0.75, 0.0]),
            ("H", [-0.4, 0.0, 1.35]),
        ]);
        let text = find_cuts(&ring, &[0], &[]).unwrap_err().to_string();
        assert!(text.contains("ring"), "{text}");
        let text = find_cuts(&dimethylphosphine(), &[], &[[1, 2]])
            .unwrap_err()
            .to_string();
        assert!(text.contains("no bond"), "{text}");
        assert!(probe("Xy").unwrap_err().to_string().contains("AuCl"));
    }

    #[test]
    fn a_probe_is_put_on_the_lone_pair() {
        let sys = dimethylphosphine();
        for p in PROBES {
            let all = attach(&sys, 0, &p).unwrap();
            assert_eq!(all.n_atoms(), 10 + p.1.len());
            let x = all.coords_flat_bohr();
            // Opposite to the bonds, and nothing of the probe near the ligand.
            assert!(x[32] > 3.0, "{} {}", p.0, x[32]);
            for a in 0..10 {
                for b in 11..all.n_atoms() {
                    let r = (0..3)
                        .map(|k| (x[3 * a + k] - x[3 * b + k]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    assert!(r > 3.4, "{}: {a} {b} {r}", p.0);
                }
            }
        }
    }
}
