//! The geometric and steric descriptors, and those of the size and shape of the molecule and
//! the radial codes, by name: [`evaluate`] checks the inputs against the registry
//! ([`crate::registry`]) and computes the components over any [`Real`], so that the same call
//! gives values (`f64`) or derivatives (the automatic differentiation of mopt-rs). The
//! descriptors of the graph are those of [`crate::graph_eval`].
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::elements::{bondi_radius_angstrom, symbol, ANGSTROM_TO_BOHR};
use crate::error::{DescriptorError, Result};
use crate::geometry::{
    bird_index, bond_length_alternation, ch_pi_angle, distances_to_ring, homa, inertia_planarity,
    julg_index, max_deviation, over_ring, planarity_rms, plane_angle, poav_pyramidalization,
    puckering_amplitude, puckering_phi, puckering_theta, ring_frame, torsion,
};
use crate::radial::{morse, rdf};
use crate::real::{bond_angle, centroid, norm2, sub, Real, V3};
use crate::registry::{Arg, Descriptor};
use crate::shape_indices as shape;
use crate::sterics::{buried_volume, cone_angle, shadow_solid_angle, solid_cone_angle, sterimol};
use crate::surface::{face_areas, SurfaceSettings};

/// The atoms a descriptor is computed on.
#[derive(Debug, Clone, Copy)]
pub struct Structure<'a, R> {
    /// Positions (Bohr).
    pub positions: &'a [V3<R>],
    /// Atomic numbers.
    pub elements: &'a [u8],
    /// Van der Waals radii (Bohr) of the atoms for the steric descriptors and the surfaces;
    /// `None`: those of Bondi ([`bondi_radius_angstrom`]).
    pub radii: Option<&'a [f64]>,
}

impl<R: Real> Structure<'_, R> {
    /// The van der Waals radius (Bohr) of atom `k`.
    pub fn radius(&self, k: usize) -> Result<f64> {
        if let Some(r) = self.radii {
            return r
                .get(k)
                .copied()
                .ok_or_else(|| DescriptorError::new("fewer radii than atoms"));
        }
        let z = self.elements.get(k).copied().unwrap_or(0);
        bondi_radius_angstrom(z)
            .map(|r| r * ANGSTROM_TO_BOHR)
            .ok_or_else(|| {
                DescriptorError::new(format!(
                    "Bondi gives no van der Waals radius for {} (atom {}); give the radii",
                    symbol(z),
                    k + 1
                ))
            })
    }

    fn at(&self, atoms: &[usize]) -> Vec<V3<R>> {
        atoms.iter().map(|&k| self.positions[k]).collect()
    }

    fn z(&self, atoms: &[usize]) -> Vec<u8> {
        atoms
            .iter()
            .map(|&k| self.elements.get(k).copied().unwrap_or(0))
            .collect()
    }
}

/// Check the inputs `args` of `d` against its registry entry and the number of atoms `n`.
pub fn check_args(d: &Descriptor, args: &[Vec<usize>], n: usize) -> Result<()> {
    if args.len() != d.args.len() {
        return Err(DescriptorError::new(format!(
            "{} takes {} inputs ({}), got {}",
            d.name,
            d.args.len(),
            crate::registry::inputs_text(d),
            args.len()
        )));
    }
    for (k, (kind, atoms)) in d.args.iter().zip(args).enumerate() {
        if let Some(bad) = atoms.iter().find(|&&a| a >= n) {
            return Err(DescriptorError::new(format!(
                "{}: atom {} of input {} is beyond the {n} atoms",
                d.name,
                bad + 1,
                k + 1
            )));
        }
        let ok = match kind {
            Arg::Ring | Arg::Path => atoms.len() >= 3,
            Arg::Atom => atoms.len() == 1,
            Arg::Point | Arg::Atoms => !atoms.is_empty(),
            Arg::Pairs => !atoms.is_empty() && atoms.len() % 2 == 0,
        };
        if !ok {
            return Err(DescriptorError::new(format!(
                "{}: input {} must be {} ({} atoms given)",
                d.name,
                k + 1,
                match kind {
                    Arg::Ring => "a ring of at least three atoms in their order",
                    Arg::Path => "a chain of at least three atoms in their order",
                    Arg::Atom => "one atom",
                    Arg::Point | Arg::Atoms => "at least one atom",
                    Arg::Pairs => "pairs of atoms (an even number of atoms)",
                },
                atoms.len()
            )));
        }
    }
    Ok(())
}

/// The ring atom of `ring` nearest the point `p` (by value) with its place in the ring.
fn nearest<R: Real>(ring: &[V3<R>], p: V3<R>) -> usize {
    let mut best = (0, f64::INFINITY);
    for (k, q) in ring.iter().enumerate() {
        let d = norm2(sub(*q, p)).val();
        if d < best.1 {
            best = (k, d);
        }
    }
    best.0
}

/// The parameter `k` of `params` (the registry's default where it is missing).
fn param(d: &Descriptor, params: &[f64], k: usize) -> f64 {
    params
        .get(k)
        .copied()
        .or_else(|| d.params.get(k).map(|p| p.default))
        .unwrap_or(f64::NAN)
}

/// The components of the geometric or steric descriptor `d` of `s` on the inputs `args`
/// (atom indices into `s`) with the parameters `params` (in the order of the registry; missing
/// ones take their defaults).
pub fn evaluate<R: Real>(
    d: &Descriptor,
    s: &Structure<'_, R>,
    args: &[Vec<usize>],
    params: &[f64],
) -> Result<Vec<R>> {
    if d.class.electronic() {
        return Err(DescriptorError::new(format!(
            "{} is electronic: it comes from the orbitals of a calculator",
            d.name
        )));
    }
    if d.class.graph() {
        return Err(DescriptorError::new(format!(
            "{} is a descriptor of the bond graph (graph_eval)",
            d.name
        )));
    }
    check_args(d, args, s.positions.len())?;
    if s.elements.len() != s.positions.len() {
        return Err(DescriptorError::new("one element for each position"));
    }
    let p = |k: usize| param(d, params, k);
    let first = || s.at(&args[0]);
    let one = |k: usize| s.positions[args[k][0]];
    let radii_of =
        |atoms: &[usize]| -> Result<Vec<f64>> { atoms.iter().map(|&k| s.radius(k)).collect() };
    let masses = || shape::masses_of(&s.z(&args[0]));
    match d.name {
        "principal_moments" => return Ok(shape::principal_moments(&first(), &masses()?)?.to_vec()),
        "morse" => return morse(&first(), &vec![1.0; args[0].len()]),
        "morse_mass" => return morse(&first(), &masses()?),
        "rdf" => return rdf(&first(), &vec![1.0; args[0].len()], p(0)),
        _ => {}
    }
    let v = match d.name {
        "radius_of_gyration" => shape::radius_of_gyration(&first(), &masses()?)?,
        "npr1" => shape::npr(&first(), &masses()?)?[0],
        "npr2" => shape::npr(&first(), &masses()?)?[1],
        "asphericity" => shape::asphericity(&first(), &masses()?)?,
        "eccentricity" => shape::eccentricity(&first(), &masses()?)?,
        "spherocity" => shape::spherocity(&first())?,
        "inertial_shape_factor" => shape::inertial_shape_factor(&first(), &masses()?)?,
        "gravitational_index" => shape::gravitational(&first(), &masses()?, None)?,
        "gravitational_bonds" => {
            // The atoms of the pairs, each once, and the pairs over them.
            let mut atoms: Vec<usize> = Vec::new();
            for &a in &args[0] {
                if !atoms.contains(&a) {
                    atoms.push(a);
                }
            }
            let at = |a: usize| atoms.iter().position(|&b| b == a).unwrap_or(0);
            let pairs: Vec<(usize, usize)> =
                args[0].chunks(2).map(|c| (at(c[0]), at(c[1]))).collect();
            shape::gravitational(
                &s.at(&atoms),
                &shape::masses_of(&s.z(&atoms))?,
                Some(&pairs),
            )?
        }
        "geometric_radius" => shape::geometric_extent(&first(), p(0))?[0],
        "geometric_diameter" => shape::geometric_extent(&first(), p(0))?[1],
        "geometric_shape_index" => shape::geometric_extent(&first(), p(0))?[2],
        "ring_centroid" => return Ok(ring_frame(&first())?.centroid.to_vec()),
        "ring_normal" => return Ok(ring_frame(&first())?.normal.to_vec()),
        "ring_planarity" => planarity_rms(&first())?,
        "ring_max_deviation" => max_deviation(&first(), p(0))?,
        "ring_inertia_planarity" => inertia_planarity(&first())?,
        "homa" => homa(&first(), &s.z(&args[0]))?.homa,
        "homa_en" => homa(&first(), &s.z(&args[0]))?.en,
        "homa_geo" => homa(&first(), &s.z(&args[0]))?.geo,
        "bird_index" => bird_index(&first(), &s.z(&args[0]))?,
        "julg_index" => julg_index(&first())?,
        "bla" => bond_length_alternation(&first(), false)?,
        "ring_bla" => bond_length_alternation(&first(), true)?,
        "cp_amplitude" => puckering_amplitude(&first())?,
        "cp_theta" => puckering_theta(&first())?,
        "cp_phi" => puckering_phi(&first())?,
        "substituent_torsion" => {
            let ring = first();
            let n = ring.len();
            let (x, y) = (one(1), one(2));
            let ipso = nearest(&ring, x);
            torsion(ring[(ipso + n - 1) % n], ring[ipso], x, y)
        }
        "ipso_angle" => {
            let ring = first();
            let n = ring.len();
            let ipso = nearest(&ring, one(1));
            bond_angle(ring[(ipso + n - 1) % n], ring[ipso], ring[(ipso + 1) % n])
        }
        "biaryl_torsion" => {
            let (a, b) = (first(), s.at(&args[1]));
            let mut best = (0, 0, f64::INFINITY);
            for (i, pa) in a.iter().enumerate() {
                for (j, pb) in b.iter().enumerate() {
                    let d2 = norm2(sub(*pa, *pb)).val();
                    if d2 < best.2 {
                        best = (i, j, d2);
                    }
                }
            }
            let (i, j) = (best.0, best.1);
            let (na, nb) = (a.len(), b.len());
            torsion(a[(i + na - 1) % na], a[i], b[j], b[(j + nb - 1) % nb])
        }
        "ring_plane_angle" => plane_angle(&first(), &s.at(&args[1]))?,
        "stack_distance" | "stack_height" | "stack_offset" | "stack_slip_angle" => {
            let other = centroid(&s.at(&args[1]));
            let o = over_ring(&first(), other)?;
            match d.name {
                "stack_distance" => o.distance,
                "stack_height" => o.height,
                "stack_offset" => o.offset,
                _ => o.slip_angle,
            }
        }
        "ch_pi_distance" => over_ring(&first(), one(2))?.distance,
        "ch_pi_height" => over_ring(&first(), one(2))?.height,
        "ch_pi_angle" => ch_pi_angle(&first(), one(1), one(2))?,
        "cation_pi_distance" => over_ring(&first(), centroid(&s.at(&args[1])))?.distance,
        "cation_pi_angle" => over_ring(&first(), centroid(&s.at(&args[1])))?.slip_angle,
        "metal_ring_distance" => over_ring(&first(), one(1))?.distance,
        "metal_ring_height" => over_ring(&first(), one(1))?.height,
        "metal_ring_slip" => over_ring(&first(), one(1))?.offset,
        "metal_ring_mean" => distances_to_ring(&first(), one(1))?.0,
        "metal_ring_spread" => distances_to_ring(&first(), one(1))?.1,
        "poav" => {
            let n = s.at(&args[1]);
            if n.len() != 3 {
                return Err(DescriptorError::new(format!(
                    "poav: the centre needs three neighbours, got {}",
                    n.len()
                )));
            }
            poav_pyramidalization(one(0), [n[0], n[1], n[2]])?
        }
        "face_area_up" | "face_area_down" => {
            // The ring atoms followed by the surroundings that are not ring atoms.
            let mut atoms = args[0].clone();
            atoms.extend(args[1].iter().filter(|a| !args[0].contains(a)));
            let positions = s.at(&atoms);
            let radii = radii_of(&atoms)?;
            let ring: Vec<usize> = (0..args[0].len()).collect();
            let settings = SurfaceSettings {
                probe: p(0),
                width: p(1),
                face_width: p(2),
                points: p(3).max(1.0) as usize,
            };
            let a = face_areas(&ring, &positions, &radii, &settings)?;
            if d.name == "face_area_up" {
                a.up
            } else {
                a.down
            }
        }
        "cone_angle" => {
            let (metal, donor_atom) = (args[0][0], args[1][0]);
            let mut ligand: Vec<usize> = args[2].iter().copied().filter(|&a| a != metal).collect();
            if !ligand.contains(&donor_atom) {
                ligand.insert(0, donor_atom);
            }
            let donor = ligand.iter().position(|&a| a == donor_atom).unwrap_or(0);
            cone_angle(one(0), &s.at(&ligand), &radii_of(&ligand)?, donor, p(0))?
        }
        "solid_cone_angle" | "shielding_g" => {
            let ligand: Vec<usize> = args[1]
                .iter()
                .copied()
                .filter(|&a| a != args[0][0])
                .collect();
            let omega = shadow_solid_angle(
                one(0),
                &s.at(&ligand),
                &radii_of(&ligand)?,
                p(0),
                p(1).max(1.0) as usize,
            )?;
            if d.name == "solid_cone_angle" {
                solid_cone_angle(omega)
            } else {
                omega * R::from_f64(100.0 / (4.0 * core::f64::consts::PI))
            }
        }
        "buried_volume" => {
            let ligand: Vec<usize> = args[1]
                .iter()
                .copied()
                .filter(|&a| a != args[0][0])
                .collect();
            let radii: Vec<f64> = radii_of(&ligand)?.iter().map(|r| r * p(3)).collect();
            buried_volume(one(0), &s.at(&ligand), &radii, p(0), p(1), p(2))?
        }
        "sterimol_l" | "sterimol_b1" | "sterimol_b5" => {
            let first_atom = args[1][0];
            let mut sub_atoms: Vec<usize> = args[2]
                .iter()
                .copied()
                .filter(|&a| a != args[0][0])
                .collect();
            if !sub_atoms.contains(&first_atom) {
                sub_atoms.insert(0, first_atom);
            }
            let k = sub_atoms.iter().position(|&a| a == first_atom).unwrap_or(0);
            let st = sterimol(
                one(0),
                &s.at(&sub_atoms),
                &radii_of(&sub_atoms)?,
                k,
                p(0),
                p(1).max(1.0) as usize,
            )?;
            match d.name {
                "sterimol_l" => st.l,
                "sterimol_b1" => st.b1,
                _ => st.b5,
            }
        }
        other => {
            return Err(DescriptorError::new(format!(
                "{other} has no geometric evaluation"
            )))
        }
    };
    Ok(vec![v])
}

/// [`evaluate`] by the name of the descriptor with its default parameters.
pub fn evaluate_named<R: Real>(
    name: &str,
    s: &Structure<'_, R>,
    args: &[Vec<usize>],
) -> Result<Vec<R>> {
    let d = crate::registry::find(name)
        .ok_or_else(|| DescriptorError::new(format!("no descriptor called '{name}'")))?;
    evaluate(d, s, args, &d.defaults())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::registry::{geometric, REGISTRY};
    use crate::testing::{rotated, test_molecule, translated};

    /// Every geometric descriptor computes on the test molecule with its inputs, and is
    /// invariant under translations and rotations (the ring normal turns with the molecule).
    #[test]
    fn every_descriptor_computes_and_is_invariant() {
        let (pos, z) = test_molecule();
        let s = Structure {
            positions: &pos,
            elements: &z,
            radii: None,
        };
        let moved = translated(&rotated(&pos), [1.3, -2.1, 0.7]);
        let sm = Structure {
            positions: &moved,
            elements: &z,
            radii: None,
        };
        let mut count = 0;
        for d in geometric() {
            let args = crate::testing::inputs_of(d.name);
            let mut params = d.defaults();
            // Lighter grids for the test.
            for (k, p) in d.params.iter().enumerate() {
                match p.name {
                    "points" => params[k] = 300.0,
                    "spacing" => params[k] = 0.4,
                    _ => {}
                }
            }
            let a = evaluate(d, &s, &args, &params).unwrap_or_else(|e| panic!("{}: {e}", d.name));
            let b = evaluate(d, &sm, &args, &params).unwrap();
            assert_eq!(a.len(), d.components.len(), "{}", d.name);
            if matches!(d.name, "ring_centroid" | "ring_normal") {
                continue;
            }
            for (x, y) in a.iter().zip(&b) {
                assert!(x.is_finite(), "{}: {x}", d.name);
                assert!(
                    (x - y).abs() < 1e-8 * (1.0 + x.abs()),
                    "{}: {x} moved {y}",
                    d.name
                );
            }
            count += 1;
        }
        assert!(count >= 38, "{count}");
        // Electronic descriptors are not evaluated here.
        let e = REGISTRY.iter().find(|d| d.class.electronic()).unwrap();
        assert!(evaluate(e, &s, &[], &[]).is_err());
        // Wrong inputs are refused with the reason.
        let homa = crate::registry::find("homa").unwrap();
        let err = evaluate(homa, &s, &[vec![0, 1]], &[]).unwrap_err().0;
        assert!(err.contains("ring of at least three"), "{err}");
        let err = evaluate(homa, &s, &[vec![0, 1, 99]], &[]).unwrap_err().0;
        assert!(err.contains("beyond"), "{err}");
    }

    /// The gradient of every component of every geometric descriptor by dual numbers agrees with
    /// central differences of its values (the Hessians are checked in mopt-rs with its
    /// hyper-dual numbers).
    #[test]
    fn automatic_gradients_match_central_differences() {
        use crate::testing::{central_difference, gradient, Dual};
        let (pos, z) = test_molecule();
        let x: Vec<f64> = pos.iter().flatten().copied().collect();
        for d in geometric() {
            let args = crate::testing::inputs_of(d.name);
            let mut params = d.defaults();
            for (k, p) in d.params.iter().enumerate() {
                match p.name {
                    "points" => params[k] = 200.0,
                    "spacing" => params[k] = 0.4,
                    _ => {}
                }
            }
            for comp in 0..d.components.len() {
                let ad = gradient(&x, &|p: &[[Dual; 3]]| {
                    let s = Structure {
                        positions: p,
                        elements: &z,
                        radii: None,
                    };
                    evaluate(d, &s, &args, &params).unwrap()[comp]
                });
                let fd = central_difference(&x, 1e-5, &|p: &[[f64; 3]]| {
                    let s = Structure {
                        positions: p,
                        elements: &z,
                        radii: None,
                    };
                    evaluate(d, &s, &args, &params).unwrap()[comp]
                });
                let scale = ad.iter().fold(1.0f64, |m, v| m.max(v.abs()));
                for (i, (a, b)) in ad.iter().zip(&fd).enumerate() {
                    assert!(
                        (a - b).abs() < 2e-6 * scale,
                        "{} [{comp}] coordinate {i}: AD {a} differences {b}",
                        d.name
                    );
                }
            }
        }
    }

    /// The descriptors of the molecule as a whole do not depend on the numbering of the atoms.
    #[test]
    fn molecular_descriptors_are_invariant_under_renumbering() {
        let (pos, z) = test_molecule();
        let n = pos.len();
        // new index of old atom i: (7 i + 3) mod n (n = 22 and 7 are coprime).
        let order: Vec<usize> = (0..n).map(|i| (7 * i + 3) % n).collect();
        let mut pos2 = vec![[0.0; 3]; n];
        let mut z2 = vec![0u8; n];
        for i in 0..n {
            pos2[order[i]] = pos[i];
            z2[order[i]] = z[i];
        }
        let s = Structure {
            positions: &pos,
            elements: &z,
            radii: None,
        };
        let s2 = Structure {
            positions: &pos2,
            elements: &z2,
            radii: None,
        };
        let mut count = 0;
        for d in geometric().filter(|d| d.class.molecular()) {
            let args = crate::testing::inputs_of(d.name);
            let args2: Vec<Vec<usize>> = args
                .iter()
                .map(|g| g.iter().map(|&a| order[a]).collect())
                .collect();
            let a = evaluate(d, &s, &args, &d.defaults()).unwrap();
            let b = evaluate(d, &s2, &args2, &d.defaults()).unwrap();
            for (x, y) in a.iter().zip(&b) {
                assert!(
                    (x - y).abs() < 1e-9 * (1.0 + x.abs()),
                    "{}: {x} {y}",
                    d.name
                );
            }
            count += a.len();
        }
        assert_eq!(count, 15 + 64 + 30);
    }
}
