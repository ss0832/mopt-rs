//! The requests of the module: a JSON object with `"op"` and its arguments in, a JSON object
//! out (`"ok": true` and the results, or `"ok": false` and `"error"`). Atom indices count from
//! 0; coordinates are in Angstrom; energies in kcal/mol.
//!
//! | `op` | arguments | results |
//! |---|---|---|
//! | `version` | | `version`, `ops` |
//! | `parse` | `smiles` | `molecule` |
//! | `write_smiles` | `molecule` | `smiles` |
//! | `embed` | `smiles` or `molecule`, `seed` (0), `relax` (true) | `molecule` (hydrogens as atoms), `coords`, `energy`, `xyz` |
//! | `perceive` | `elements` (symbols or numbers), `coords`, `charge` (0) | `molecule` |
//! | `uff_energy` | `molecule`, `coords` | `energy`, `components`, `types` |
//! | `relax` | `molecule`, `coords`, `frozen` ([]), `max_iterations` (2000), `gradient_tolerance` (0.01) | `coords`, `energy`, `converged`, `iterations` |
//! | `edit` | `molecule`, `coords`, `operation`, ... (below) | `molecule`, `coords`, `old_to_new`, `added`, `energy`, `converged`, `clash_score` |
//! | `fragments` | | `names` |
//! | `descriptors` | `smiles` or `molecule` | the descriptors |
//! | `wavefunction` | `text` (Molden, fchk, wfn or wfx), `spinors` (the JSON file of mopt-rs), `frame` (0), `properties` (true) | `frames` (elements, coords, orbitals, modes with IR and Raman intensities, charges, nuclear charges, energy, dipole, Mulliken charges, Mayer bond orders, density blocks), `spinors` |
//! | `orbital_surface` | `text`, `frame`, `spinors`, `field` (`kind` orbital, density or spinor; `spin`, `index`, `part`), `spacing` (0.25 Bohr), `margin` (4 Bohr), `iso`, `max_points`, `max_triangles` | `positive`, `negative` (triangles), `grid` |
//! | `isosurface` | `grid` (`origin`, `spacing`, `dims`, or `origin`, `axes`, `dims`), `values`, `colours` (not with `axes`), `iso`, `signed` | `positive`, `positive_colours`, `negative`, `negative_colours` |
//! | `igm` | `elements` and `coords`, or `text` (IGMH), `fragments` (lists) or `fragment_mode` (auto, molecules, groups, atoms), `charge`, `density_cutoff` (auto, off or a.u.), `spacing` (0.2), `margin` (2.5) | `kind`, `grid`, `dg_inter`, `dg_intra`, `sign_l2_rho`, `fragments`, `fragment_mode`, `cut_bonds`, `density_cutoff`, `hidden_points`, `attractive_points`, `repulsive_points` |
//! | `geometry_descriptors` | `elements`, `coords`, `charge` (0), `points` (400) | shape, volume, SASA, logP, bonds, rings with HOMA, planarity, puckering |
//! | `descriptor` | `name` (of mopt-descriptors), `elements`, `coords`, `args` | `values` (atomic units) |
//! | `walsh` | `text` (frames of a scan), `spin` (alpha) | `energies`, `occupations` of every frame, `tracks` (each orbital of the first frame in every frame), `smallest_overlap` |
//! | `read_file` | `name`, `text` (any file of `mopt_descriptors::files`) | `kind` (wavefunction, output, volume); an output: `program`, `frames`, `cell`, `vibrations` (`frame`, `wavenumbers`, `displacements`, `ir`, `raman`), `shieldings`, `charges`, `orbitals`, `hessian_order`, `charge_multiplicity`, `notes`; a volume: `format`, `title`, `unit`, `elements`, `coords`, `cell`, `grid` (`origin`, `axes`, `dims`), `sets` (`name`, `values`, `min`, `max`) |
//! | `modes_from_hessian` | `name`, `text` (ORCA .hess or xtb hessian), `elements`, `coords` | `wavenumbers`, `displacements` |
//! | `spectrum` | `kind` (ir, raman), `wavenumbers`, `ir` or `raman`, `scale` (1), `shape` (lorentzian), `width` (10 cm^-1), `points` (2000), `range` | `title`, `x_label`, `y_label`, `reversed`, `sticks` (`position`, `intensity`, `mode`), `x`, `y`, `csv`, `svg` |
//! | `nmr_spectrum` | `elements`, `coords`, `charge` (0), `shieldings`, `element`, `reference`, `shape`, `width` (0.05 ppm), `points`, `range` | as `spectrum`, the sticks with their `atoms`; `classes`, `note` |
//!
//! Grids and triangles go as base64 of little-endian 32-bit floats; the requests of the viewer
//! are in [`crate::view`] and [`crate::files`].
//!
//! `edit` operations: `replace` (`target`, `fragment`), `delete` (`target`, `caps` true),
//! `insert` (`left`, `right`, `fragment`), `contract` (`target`, `fragment` or none), `resize`
//! (`target`, `fragment`), `excise` (`target`, `order` "single"), `ligand` (`center`,
//! `remove`, `add`: fragments, `geometry`, `vacant_sites` 0); `fragment` is a built-in name or
//! a SMILES with ports `[*:1]`; `options`: `relax`, `relax_iterations`, `gradient_tolerance`,
//! `frozen`, `seed`, `clash_scale`, `clash_trials`, `preserve_stereo`, `check_clashes`.
//!
//! A `molecule` is `{"atoms": [{"z" or "symbol", "charge", "isotope", "hydrogens",
//! "aromatic", "map"}], "bonds": [{"a", "b", "order", "kekule"}], "tetrahedral":
//! [{"center", "neighbors" (-1 for an implicit H or lone pair), "clockwise"}], "cis_trans":
//! [{"a", "b", "ref_a", "ref_b", "trans"}]}`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use mopt_chem::build::{embed_with, EmbedOptions};
use mopt_chem::descriptors::descriptors;
use mopt_chem::edit::{self, CoordinationGeometry, EditOptions, EditResult, Structure};
use mopt_chem::fragments::{Fragment, NAMES};
use mopt_chem::perceive::{self, HydrogenRule};
use mopt_chem::uff::{self, RelaxOptions};
use mopt_chem::{
    element, smiles, Atom, Bond, BondOrder, CisTrans, Molecule, Tetrahedral, IMPLICIT,
};

use crate::json::{num, obj, parse, text, Json};

type Res<T> = Result<T, String>;

/// Answer one request (JSON text in, JSON text out).
pub fn call(request: &str) -> String {
    let answer = parse(request).and_then(|r| dispatch(&r));
    match answer {
        Ok(Json::Obj(mut m)) => {
            m.insert(0, ("ok".into(), Json::Bool(true)));
            Json::Obj(m).dump()
        }
        Ok(other) => obj(vec![("ok", Json::Bool(true)), ("result", other)]).dump(),
        Err(e) => obj(vec![("ok", Json::Bool(false)), ("error", text(&e))]).dump(),
    }
}

const OPS: [&str; 21] = [
    "version",
    "parse",
    "write_smiles",
    "embed",
    "perceive",
    "uff_energy",
    "relax",
    "edit",
    "fragments",
    "descriptors",
    "wavefunction",
    "orbital_surface",
    "isosurface",
    "igm",
    "geometry_descriptors",
    "descriptor",
    "walsh",
    "read_file",
    "modes_from_hessian",
    "spectrum",
    "nmr_spectrum",
];

fn dispatch(r: &Json) -> Res<Json> {
    let op = r
        .get("op")
        .and_then(Json::as_str)
        .ok_or("the request has no \"op\"")?;
    match op {
        "version" => Ok(obj(vec![
            ("version", text("mopt-chem (mopt-rs)")),
            ("ops", Json::Arr(OPS.iter().map(|o| text(o)).collect())),
        ])),
        "parse" => {
            let m = smiles::parse(str_arg(r, "smiles")?).map_err(|e| e.to_string())?;
            Ok(obj(vec![("molecule", mol_json(&m))]))
        }
        "write_smiles" => {
            let m = molecule_arg(r)?;
            Ok(obj(vec![("smiles", text(&smiles::write(&m)))]))
        }
        "embed" => {
            let m = molecule_arg(r)?;
            let options = EmbedOptions {
                seed: r.get("seed").and_then(Json::as_usize).unwrap_or(0) as u64,
                relax: r.get("relax").and_then(Json::as_bool).unwrap_or(true),
                ..EmbedOptions::default()
            };
            let e = embed_with(&m, &options).map_err(|e| e.to_string())?;
            Ok(obj(vec![
                ("molecule", mol_json(&e.molecule)),
                ("coords", coords_json(&e.coords)),
                ("energy", num(e.energy)),
                ("xyz", text(&xyz_text(&e.molecule, &e.coords))),
            ]))
        }
        "perceive" => {
            let els = r
                .get("elements")
                .and_then(Json::as_array)
                .ok_or("\"elements\" is missing")?;
            let z: Vec<u8> = els
                .iter()
                .map(|e| match e {
                    Json::Str(s) => element::atomic_number_any_case(s.trim())
                        .ok_or_else(|| format!("unknown element {s}")),
                    other => other
                        .as_usize()
                        .and_then(|z| u8::try_from(z).ok())
                        .ok_or_else(|| "an element is not a symbol or number".to_string()),
                })
                .collect::<Res<_>>()?;
            let x = coords_arg(r, z.len())?;
            let q = r.get("charge").and_then(Json::as_i64).unwrap_or(0);
            let m = perceive::from_geometry(&z, &x, i32::try_from(q).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            Ok(obj(vec![("molecule", mol_json(&m))]))
        }
        "uff_energy" => {
            let m = molecule_arg(r)?;
            let x = coords_arg(r, m.atoms.len())?;
            let ff = uff::Uff::new(&m).map_err(|e| e.to_string())?;
            let c = ff.components(&x);
            Ok(obj(vec![
                ("energy", num(c.total())),
                (
                    "components",
                    obj(vec![
                        ("bond", num(c.bond)),
                        ("angle", num(c.angle)),
                        ("torsion", num(c.torsion)),
                        ("inversion", num(c.inversion)),
                        ("vdw", num(c.vdw)),
                    ]),
                ),
                (
                    "types",
                    Json::Arr(ff.types().iter().map(|t| text(t)).collect()),
                ),
            ]))
        }
        "relax" => {
            let m = molecule_arg(r)?;
            let x = coords_arg(r, m.atoms.len())?;
            let options = RelaxOptions {
                max_iterations: r
                    .get("max_iterations")
                    .and_then(Json::as_usize)
                    .unwrap_or(2000),
                gradient_tolerance: r
                    .get("gradient_tolerance")
                    .and_then(Json::as_f64)
                    .unwrap_or(0.01),
                frozen: indices(r.get("frozen"), m.atoms.len())?,
                ..RelaxOptions::default()
            };
            let out = uff::relax(&m, &x, &options).map_err(|e| e.to_string())?;
            Ok(obj(vec![
                ("coords", coords_json(&out.coords)),
                ("energy", num(out.energy)),
                ("converged", Json::Bool(out.converged)),
                ("iterations", num(out.iterations as f64)),
            ]))
        }
        "edit" => edit_request(r),
        "fragments" => Ok(obj(vec![(
            "names",
            Json::Arr(NAMES.iter().map(|n| text(n)).collect()),
        )])),
        "descriptors" => {
            let m = molecule_arg(r)?;
            let d = descriptors(&m);
            Ok(obj(vec![
                ("formula", text(&d.formula)),
                ("molecular_weight", num(d.molecular_weight)),
                ("heavy_atoms", num(d.heavy_atoms as f64)),
                ("charge", num(f64::from(d.charge))),
                ("rings", num(d.rings as f64)),
                ("aromatic_rings", num(d.aromatic_rings as f64)),
                ("rotatable_bonds", num(d.rotatable_bonds as f64)),
                ("hbond_donors", num(d.hbond_donors as f64)),
                ("hbond_acceptors", num(d.hbond_acceptors as f64)),
                ("fraction_sp3", num(d.fraction_sp3)),
                ("logp", num(d.logp)),
            ]))
        }
        "wavefunction" => crate::view::wavefunction(r),
        "orbital_surface" => crate::view::orbital_surface(r),
        "isosurface" => crate::view::isosurface(r),
        "igm" => crate::view::igm(r),
        "geometry_descriptors" => crate::view::geometry_descriptors(r),
        "descriptor" => crate::view::descriptor(r),
        "walsh" => crate::view::walsh(r),
        "read_file" => crate::files::read_file(r),
        "modes_from_hessian" => crate::files::modes_from_hessian(r),
        "spectrum" => crate::files::spectrum(r),
        "nmr_spectrum" => crate::files::nmr_spectrum(r),
        other => Err(format!("unknown op {other:?}")),
    }
}

fn str_arg<'a>(r: &'a Json, key: &str) -> Res<&'a str> {
    r.get(key)
        .and_then(Json::as_str)
        .ok_or_else(|| format!("\"{key}\" is missing"))
}

fn indices(v: Option<&Json>, n: usize) -> Res<Vec<usize>> {
    let Some(v) = v else {
        return Ok(Vec::new());
    };
    let a = v.as_array().ok_or("a list of atom indices is expected")?;
    a.iter()
        .map(|x| {
            x.as_usize()
                .filter(|&i| i < n)
                .ok_or_else(|| format!("no atom {}", x.dump()))
        })
        .collect()
}

fn coords_arg(r: &Json, n: usize) -> Res<Vec<[f64; 3]>> {
    let a = r
        .get("coords")
        .and_then(Json::as_array)
        .ok_or("\"coords\" is missing")?;
    if a.len() != n {
        return Err(format!("{} positions for {n} atoms", a.len()));
    }
    a.iter()
        .map(|p| {
            let p = p.as_array().ok_or("a position is not a list")?;
            match p {
                [x, y, z] => match (x.as_f64(), y.as_f64(), z.as_f64()) {
                    (Some(x), Some(y), Some(z))
                        if x.is_finite() && y.is_finite() && z.is_finite() =>
                    {
                        Ok([x, y, z])
                    }
                    _ => Err("a position is not three numbers".into()),
                },
                _ => Err("a position is not three numbers".into()),
            }
        })
        .collect()
}

fn coords_json(x: &[[f64; 3]]) -> Json {
    Json::Arr(
        x.iter()
            .map(|p| Json::Arr(p.iter().map(|v| num(*v)).collect()))
            .collect(),
    )
}

fn xyz_text(m: &Molecule, x: &[[f64; 3]]) -> String {
    let mut s = format!("{}\n\n", m.atoms.len());
    for (a, p) in m.atoms.iter().zip(x) {
        s.push_str(&format!(
            "{} {:.6} {:.6} {:.6}\n",
            a.symbol(),
            p[0],
            p[1],
            p[2]
        ));
    }
    s
}

fn mol_json(m: &Molecule) -> Json {
    let idx = |i: usize| if i == IMPLICIT { -1.0 } else { i as f64 };
    obj(vec![
        (
            "atoms",
            Json::Arr(
                m.atoms
                    .iter()
                    .map(|a| {
                        obj(vec![
                            ("z", num(f64::from(a.z))),
                            ("symbol", text(a.symbol())),
                            ("charge", num(f64::from(a.charge))),
                            ("isotope", num(f64::from(a.isotope))),
                            ("hydrogens", num(f64::from(a.hydrogens))),
                            ("aromatic", Json::Bool(a.aromatic)),
                            ("map", num(f64::from(a.map))),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "bonds",
            Json::Arr(
                m.bonds
                    .iter()
                    .map(|b| {
                        obj(vec![
                            ("a", num(b.a as f64)),
                            ("b", num(b.b as f64)),
                            ("order", text(b.order.name())),
                            ("kekule", text(b.kekule.name())),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "tetrahedral",
            Json::Arr(
                m.tetrahedral
                    .iter()
                    .map(|t| {
                        obj(vec![
                            ("center", num(t.center as f64)),
                            (
                                "neighbors",
                                Json::Arr(t.neighbors.iter().map(|&n| num(idx(n))).collect()),
                            ),
                            ("clockwise", Json::Bool(t.clockwise)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "cis_trans",
            Json::Arr(
                m.cis_trans
                    .iter()
                    .map(|c| {
                        obj(vec![
                            ("a", num(c.a as f64)),
                            ("b", num(c.b as f64)),
                            ("ref_a", num(c.ref_a as f64)),
                            ("ref_b", num(c.ref_b as f64)),
                            ("trans", Json::Bool(c.trans)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

/// The molecule of `"smiles"` or `"molecule"`.
fn molecule_arg(r: &Json) -> Res<Molecule> {
    if let Some(s) = r.get("smiles").and_then(Json::as_str) {
        return smiles::parse(s).map_err(|e| e.to_string());
    }
    let v = r
        .get("molecule")
        .ok_or("\"smiles\" or \"molecule\" is missing")?;
    molecule_from(v)
}

fn molecule_from(v: &Json) -> Res<Molecule> {
    let atoms = v
        .get("atoms")
        .and_then(Json::as_array)
        .ok_or("the molecule has no \"atoms\"")?;
    let mut m = Molecule::new();
    for a in atoms {
        let z = match (
            a.get("z").and_then(Json::as_usize),
            a.get("symbol").and_then(Json::as_str),
        ) {
            (Some(z), _) => u8::try_from(z).ok().filter(|&z| z <= element::MAX_Z),
            (None, Some(s)) => element::atomic_number_any_case(s.trim()),
            _ => None,
        }
        .ok_or("an atom has no valid \"z\" or \"symbol\"")?;
        let mut atom = Atom::new(z);
        let int = |k: &str| a.get(k).and_then(Json::as_i64).unwrap_or(0);
        atom.charge = i8::try_from(int("charge")).map_err(|e| e.to_string())?;
        atom.isotope = u16::try_from(int("isotope")).map_err(|e| e.to_string())?;
        atom.hydrogens = u8::try_from(int("hydrogens")).map_err(|e| e.to_string())?;
        atom.map = u16::try_from(int("map")).map_err(|e| e.to_string())?;
        atom.aromatic = a.get("aromatic").and_then(Json::as_bool).unwrap_or(false);
        m.add_atom(atom);
    }
    let n = m.atoms.len();
    let mut kekule_given = true;
    for b in v.get("bonds").and_then(Json::as_array).unwrap_or(&[]) {
        let end = |k: &str| {
            b.get(k)
                .and_then(Json::as_usize)
                .filter(|&i| i < n)
                .ok_or_else(|| format!("a bond has no valid \"{k}\""))
        };
        let (a, c) = (end("a")?, end("b")?);
        if a == c || m.bond_between(a, c).is_some() {
            return Err(format!(
                "bond {a}-{c} is repeated or joins an atom to itself"
            ));
        }
        let order_of = |k: &str| -> Res<Option<BondOrder>> {
            match b.get(k) {
                None => Ok(None),
                Some(Json::Str(s)) => BondOrder::from_name(s)
                    .map(Some)
                    .ok_or_else(|| format!("unknown bond order {s:?}")),
                Some(Json::Num(x)) => BondOrder::from_name(&x.to_string())
                    .map(Some)
                    .ok_or_else(|| format!("unknown bond order {x}")),
                Some(_) => Err("a bond order is not a name or number".into()),
            }
        };
        let order = order_of("order")?.unwrap_or(BondOrder::Single);
        let mut bond = Bond::new(a, c, order);
        match order_of("kekule")? {
            Some(k) if k != BondOrder::Aromatic => bond.kekule = k,
            _ if order == BondOrder::Aromatic => kekule_given = false,
            _ => {}
        }
        m.bonds.push(bond);
    }
    if !kekule_given {
        let mut rule = HydrogenRule {
            fixed: vec![true; n],
        };
        perceive::kekulize(&mut m, &mut rule).map_err(|e| e.to_string())?;
    }
    let atom_index = |x: &Json| -> Res<usize> {
        match x.as_i64() {
            Some(-1) => Ok(IMPLICIT),
            Some(i) if i >= 0 && (i as usize) < n => Ok(i as usize),
            _ => Err(format!("no atom {}", x.dump())),
        }
    };
    for t in v.get("tetrahedral").and_then(Json::as_array).unwrap_or(&[]) {
        let center = atom_index(t.get("center").unwrap_or(&Json::Null))?;
        let nb = t
            .get("neighbors")
            .and_then(Json::as_array)
            .ok_or("a tetrahedral centre has no \"neighbors\"")?;
        if nb.len() != 4 || center == IMPLICIT {
            return Err("a tetrahedral centre needs a centre and four neighbours".into());
        }
        let mut neighbors = [IMPLICIT; 4];
        for (k, x) in nb.iter().enumerate() {
            neighbors[k] = atom_index(x)?;
        }
        m.tetrahedral.push(Tetrahedral {
            center,
            neighbors,
            clockwise: t.get("clockwise").and_then(Json::as_bool).unwrap_or(false),
        });
    }
    for c in v.get("cis_trans").and_then(Json::as_array).unwrap_or(&[]) {
        let get = |k: &str| -> Res<usize> {
            let i = atom_index(c.get(k).unwrap_or(&Json::Null))?;
            if i == IMPLICIT {
                return Err("a double bond configuration names no atom".into());
            }
            Ok(i)
        };
        m.cis_trans.push(CisTrans {
            a: get("a")?,
            b: get("b")?,
            ref_a: get("ref_a")?,
            ref_b: get("ref_b")?,
            trans: c.get("trans").and_then(Json::as_bool).unwrap_or(true),
        });
    }
    Ok(m)
}

fn fragment_arg(v: Option<&Json>) -> Res<Fragment> {
    let s = v
        .and_then(Json::as_str)
        .ok_or("\"fragment\" (a name or a SMILES with ports) is missing")?;
    Fragment::named_or_smiles(s).map_err(|e| e.to_string())
}

fn edit_options(r: &Json, n: usize) -> Res<EditOptions> {
    let mut o = EditOptions::default();
    let Some(v) = r.get("options") else {
        return Ok(o);
    };
    if let Some(b) = v.get("relax").and_then(Json::as_bool) {
        o.relax = b;
    }
    if let Some(k) = v.get("relax_iterations").and_then(Json::as_usize) {
        o.relax_iterations = k;
    }
    if let Some(x) = v.get("gradient_tolerance").and_then(Json::as_f64) {
        o.gradient_tolerance = x;
    }
    if let Some(k) = v.get("seed").and_then(Json::as_usize) {
        o.seed = k as u64;
    }
    if let Some(x) = v.get("clash_scale").and_then(Json::as_f64) {
        o.clash_scale = x;
    }
    if let Some(k) = v.get("clash_trials").and_then(Json::as_usize) {
        o.clash_trials = k;
    }
    if let Some(b) = v.get("preserve_stereo").and_then(Json::as_bool) {
        o.preserve_stereo = b;
    }
    if let Some(b) = v.get("check_clashes").and_then(Json::as_bool) {
        o.check_clashes = b;
    }
    o.frozen = indices(v.get("frozen"), n)?;
    Ok(o)
}

fn edit_request(r: &Json) -> Res<Json> {
    let m = molecule_arg(r)?;
    let n = m.atoms.len();
    let x = coords_arg(r, n)?;
    let s = Structure::new(m, x).map_err(|e| e.to_string())?;
    let o = edit_options(r, n)?;
    let op = str_arg(r, "operation")?;
    let target = || indices(r.get("target"), n);
    let single = |k: &str| -> Res<usize> {
        r.get(k)
            .and_then(Json::as_usize)
            .filter(|&i| i < n)
            .ok_or_else(|| format!("\"{k}\" is not an atom"))
    };
    let result: Result<EditResult, mopt_chem::ChemError> = match op {
        "replace" => edit::replace(&s, &target()?, &fragment_arg(r.get("fragment"))?, &o),
        "delete" => edit::delete(
            &s,
            &target()?,
            r.get("caps").and_then(Json::as_bool).unwrap_or(true),
            &o,
        ),
        "insert" => edit::insert(
            &s,
            single("left")?,
            single("right")?,
            &fragment_arg(r.get("fragment"))?,
            &o,
        ),
        "contract" => {
            let f = match r.get("fragment") {
                Some(Json::Null) | None => None,
                v => Some(fragment_arg(v)?),
            };
            edit::contract(&s, &target()?, f.as_ref(), &o)
        }
        "resize" => edit::resize(&s, &target()?, &fragment_arg(r.get("fragment"))?, &o),
        "excise" => {
            let order = match r.get("order").and_then(Json::as_str) {
                Some(t) => BondOrder::from_name(t).ok_or_else(|| format!("unknown order {t}"))?,
                None => BondOrder::Single,
            };
            edit::excise(&s, &target()?, order, &o)
        }
        "ligand" => {
            let add: Vec<Fragment> = r
                .get("add")
                .and_then(Json::as_array)
                .unwrap_or(&[])
                .iter()
                .map(|f| fragment_arg(Some(f)))
                .collect::<Res<_>>()?;
            let geometry = match r.get("geometry") {
                Some(Json::Str(g)) => CoordinationGeometry::from_name(g)
                    .ok_or_else(|| format!("unknown coordination geometry {g}"))?,
                Some(Json::Arr(dirs)) => CoordinationGeometry::Custom(
                    dirs.iter()
                        .map(|d| {
                            let a = d.as_array().unwrap_or(&[]);
                            let v: Vec<f64> = a.iter().filter_map(Json::as_f64).collect();
                            match v[..] {
                                [x, y, z] => Ok([x, y, z]),
                                _ => Err("a site direction is not three numbers".to_string()),
                            }
                        })
                        .collect::<Res<_>>()?,
                ),
                _ => return Err("\"geometry\" is missing".into()),
            };
            edit::ligand(
                &s,
                single("center")?,
                &indices(r.get("remove"), n)?,
                &add,
                &geometry,
                r.get("vacant_sites").and_then(Json::as_usize).unwrap_or(0),
                &o,
            )
        }
        other => return Err(format!("unknown operation {other:?}")),
    };
    let e = result.map_err(|e| e.to_string())?;
    Ok(obj(vec![
        ("molecule", mol_json(&e.structure.molecule)),
        ("coords", coords_json(&e.structure.coords)),
        (
            "old_to_new",
            Json::Arr(
                e.old_to_new
                    .iter()
                    .map(|v| v.map_or(Json::Null, |i| num(i as f64)))
                    .collect(),
            ),
        ),
        (
            "added",
            Json::Arr(e.added.iter().map(|&i| num(i as f64)).collect()),
        ),
        ("energy", e.energy.map_or(Json::Null, num)),
        ("converged", Json::Bool(e.converged)),
        ("clash_score", num(e.clash_score)),
        (
            "xyz",
            text(&xyz_text(&e.structure.molecule, &e.structure.coords)),
        ),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(req: &str) -> Json {
        let out = parse(&call(req)).unwrap();
        assert_eq!(
            out.get("ok"),
            Some(&Json::Bool(true)),
            "{req}: {}",
            out.dump()
        );
        out
    }

    #[test]
    fn requests() {
        assert_eq!(
            ok(r#"{"op":"version"}"#)
                .get("ops")
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            OPS.len()
        );
        let p = ok(r#"{"op":"parse","smiles":"C[C@H](N)O"}"#);
        let mol = p.get("molecule").unwrap().clone();
        let w = ok(&obj(vec![("op", text("write_smiles")), ("molecule", mol)]).dump());
        assert!(w.get("smiles").unwrap().as_str().unwrap().contains('@'));
        let e = ok(r#"{"op":"embed","smiles":"CCO","seed":1}"#);
        assert_eq!(e.get("coords").unwrap().as_array().unwrap().len(), 9);
        let req = obj(vec![
            ("op", text("edit")),
            ("molecule", e.get("molecule").unwrap().clone()),
            ("coords", e.get("coords").unwrap().clone()),
            ("operation", text("replace")),
            ("target", Json::Arr(vec![num(8.0)])),
            ("fragment", text("methyl")),
        ]);
        let ed = ok(&req.dump());
        assert_eq!(ed.get("coords").unwrap().as_array().unwrap().len(), 12);
        let d = ok(r#"{"op":"descriptors","smiles":"c1ccccc1O"}"#);
        assert_eq!(d.get("formula").unwrap().as_str(), Some("C6H6O"));
        let bad = parse(&call(r#"{"op":"parse","smiles":"C1CC"}"#)).unwrap();
        assert_eq!(bad.get("ok"), Some(&Json::Bool(false)));
        let bad = parse(&call("not json")).unwrap();
        assert_eq!(bad.get("ok"), Some(&Json::Bool(false)));
    }
}
