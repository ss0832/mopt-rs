//! The requests of the viewer of `moledit` on wavefunctions, grids and the shape of a molecule
//! (with `mopt-descriptors`): Molden, fchk, wfn and wfx files read ([`wavefunction`]), orbitals and
//! densities as isosurfaces ([`orbital_surface`], [`isosurface`]), the interaction regions of
//! IGM and IGMH ([`igm`]), and descriptors of the geometry ([`geometry_descriptors`],
//! [`descriptor`]). Positions in Angstrom; grids and triangles as base64 of little-endian 32-bit
//! floats ([`crate::b64`]).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use mopt_chem::groups::{self, FragmentMode};
use mopt_chem::{element, perceive};
use mopt_descriptors::elements::{bondi_radius_angstrom, BOHR_TO_ANGSTROM, PROBE_RADIUS_ANGSTROM};
use mopt_descriptors::field::{orbital_on_layers, BasisSet, DensityTerms, Grid};
use mopt_descriptors::igm::{
    components, fragments_of_lists, hide_bonding_regions, DensityCutoff, FreeAtoms, Model,
};
use mopt_descriptors::isosurface::{surface, Mesh};
use mopt_descriptors::shape::{shape, surface_and_volume};
use mopt_descriptors::wavefunction::{self as wfn, Spinors, Wavefunction};
use mopt_descriptors::{evaluate_named, Structure};

use crate::b64;
use crate::json::{num, obj, text, Json};

type Res<T> = Result<T, String>;

/// Debye per e Bohr.
const DEBYE_PER_AU: f64 = 2.541_746_473;

fn f64_of(r: &Json, key: &str, default: f64) -> f64 {
    r.get(key).and_then(Json::as_f64).unwrap_or(default)
}

fn usize_of(r: &Json, key: &str, default: usize) -> usize {
    r.get(key).and_then(Json::as_usize).unwrap_or(default)
}

fn numbers(v: &[f64]) -> Json {
    Json::Arr(v.iter().map(|x| num(*x)).collect())
}

fn floats(v: &Json) -> Res<Vec<f64>> {
    v.as_array()
        .ok_or("a list of numbers is expected")?
        .iter()
        .map(|x| x.as_f64().ok_or_else(|| "not a number".to_string()))
        .collect()
}

/// The atoms of a request: `elements` (symbols or numbers) and `coords` (Angstrom).
pub fn atoms_arg(r: &Json) -> Res<(Vec<u8>, Vec<[f64; 3]>)> {
    let els = r
        .get("elements")
        .and_then(Json::as_array)
        .ok_or("\"elements\" is missing")?;
    let z: Vec<u8> = els
        .iter()
        .map(|e| match e {
            Json::Str(s) => element::atomic_number_any_case(s.trim())
                .filter(|&z| z > 0)
                .ok_or_else(|| format!("unknown element {s}")),
            other => other
                .as_usize()
                .and_then(|z| u8::try_from(z).ok())
                .filter(|&z| (1..=118).contains(&z))
                .ok_or_else(|| "an element is not a symbol or number".to_string()),
        })
        .collect::<Res<_>>()?;
    let c = r
        .get("coords")
        .and_then(Json::as_array)
        .ok_or("\"coords\" is missing")?;
    if c.len() != z.len() {
        return Err(format!("{} positions for {} atoms", c.len(), z.len()));
    }
    let x = c
        .iter()
        .map(|p| {
            let v = floats(p)?;
            match v[..] {
                [a, b, c] if a.is_finite() && b.is_finite() && c.is_finite() => Ok([a, b, c]),
                _ => Err("a position is not three numbers".to_string()),
            }
        })
        .collect::<Res<_>>()?;
    Ok((z, x))
}

fn bohr(x: &[[f64; 3]]) -> Vec<[f64; 3]> {
    x.iter().map(|p| p.map(|v| v / BOHR_TO_ANGSTROM)).collect()
}

/// The frames of the wavefunction text `"text"`, and the spinors of `"spinors"` (the JSON file
/// of mopt-rs, as text or object) for the frame `"frame"`.
fn frames_arg(r: &Json) -> Res<(Vec<Wavefunction>, Option<Spinors>)> {
    let t = r
        .get("text")
        .and_then(Json::as_str)
        .ok_or("\"text\" (the Molden, fchk, wfn or wfx file) is missing")?;
    let frames = wfn::read(t).map_err(|e| e.to_string())?;
    let spinors = match r.get("spinors") {
        None | Some(Json::Null) => None,
        Some(v) => {
            let parsed;
            let doc = match v {
                Json::Str(s) => {
                    parsed = crate::json::parse(s)?;
                    &parsed
                }
                other => other,
            };
            let k = usize_of(r, "frame", 0);
            let wf = frames.get(k).ok_or("no such frame")?;
            Some(spinors_of(doc, wf)?)
        }
    };
    Ok((frames, spinors))
}

/// The spinors of the JSON file of mopt-rs (coefficients in the order of the Molden file).
pub fn spinors_of(v: &Json, wf: &Wavefunction) -> Res<Spinors> {
    let part = |key: &str| -> Res<Vec<Vec<f64>>> {
        v.get(key)
            .and_then(Json::as_array)
            .ok_or_else(|| format!("the spinors have no \"{key}\""))?
            .iter()
            .map(|c| wf.from_file_order(&floats(c)?).map_err(|e| e.to_string()))
            .collect()
    };
    let s = Spinors {
        energies: floats(
            v.get("energies_hartree")
                .ok_or("no energies of the spinors")?,
        )?,
        occupations: floats(
            v.get("occupations")
                .ok_or("no occupations of the spinors")?,
        )?,
        alpha_re: part("alpha_real")?,
        alpha_im: part("alpha_imaginary")?,
        beta_re: part("beta_real")?,
        beta_im: part("beta_imaginary")?,
    };
    let n = s.occupations.len();
    if [&s.alpha_re, &s.alpha_im, &s.beta_re, &s.beta_im]
        .iter()
        .any(|p| p.len() != n)
        || s.energies.len() != n
    {
        return Err("the spinors do not all have their four parts".into());
    }
    Ok(s)
}

fn set_json(set: &wfn::OrbitalSet) -> Json {
    Json::Arr(
        (0..set.len())
            .map(|k| {
                obj(vec![
                    ("energy", num(set.energies[k])),
                    ("occupation", num(set.occupations[k])),
                    ("symmetry", text(&set.symmetries[k])),
                ])
            })
            .collect(),
    )
}

fn angstrom_json(x: &[[f64; 3]]) -> Json {
    Json::Arr(
        x.iter()
            .map(|p| numbers(&p.map(|v| v * BOHR_TO_ANGSTROM)))
            .collect(),
    )
}

/// `wavefunction`: the frames of a Molden, fchk, wfn or wfx file with their orbitals, modes and
/// properties.
pub fn wavefunction(r: &Json) -> Res<Json> {
    let (frames, spinors) = frames_arg(r)?;
    let with_properties = r.get("properties").and_then(Json::as_bool).unwrap_or(true);
    let chosen = usize_of(r, "frame", 0);
    let mut out = Vec::new();
    for (k, wf) in frames.iter().enumerate() {
        let sp = if k == chosen { spinors.as_ref() } else { None };
        let mut m = vec![
            (
                "elements",
                Json::Arr(
                    wf.atomic_numbers
                        .iter()
                        .map(|&z| text(element::symbol(z).unwrap_or("X")))
                        .collect(),
                ),
            ),
            ("coords", angstrom_json(&wf.coords_bohr)),
            ("title", text(&wf.title)),
            ("n_ao", num(wf.n_ao() as f64)),
            ("alpha", set_json(&wf.alpha)),
            ("beta", wf.beta.as_ref().map_or(Json::Null, set_json)),
            (
                "structure_hash",
                wf.structure_hash.as_deref().map_or(Json::Null, text),
            ),
            (
                "geometries",
                Json::Arr(wf.geometries.iter().map(|g| angstrom_json(g)).collect()),
            ),
        ];
        m.push((
            "modes",
            wf.modes.as_ref().map_or(Json::Null, |md| {
                obj(vec![
                    ("wavenumbers", numbers(&md.wavenumbers)),
                    (
                        "displacements",
                        Json::Arr(md.displacements.iter().map(|d| numbers(d)).collect()),
                    ),
                    (
                        "ir",
                        md.ir_intensities.as_deref().map_or(Json::Null, numbers),
                    ),
                    (
                        "raman",
                        md.raman_activities.as_deref().map_or(Json::Null, numbers),
                    ),
                ])
            }),
        ));
        m.push((
            "file_charges",
            wf.charges.as_ref().map_or(Json::Null, |(name, q)| {
                obj(vec![("name", text(name)), ("values", numbers(q))])
            }),
        ));
        m.push(("energy", wf.energy.map_or(Json::Null, num)));
        m.push((
            "nuclear_charges",
            wf.nuclear_charges.as_deref().map_or(Json::Null, numbers),
        ));
        m.push((
            "file_dipole_debye",
            wf.dipole
                .map_or(Json::Null, |d| numbers(&d.map(|v| v * DEBYE_PER_AU))),
        ));
        if with_properties && wf.n_ao() > 0 && (!wf.alpha.is_empty() || sp.is_some()) {
            m.push((
                "properties",
                match wf.properties(sp) {
                    Ok(p) => {
                        let n = wf.atomic_numbers.len();
                        let mut bonds = Vec::new();
                        if let Some(b) = &p.mayer {
                            for i in 0..n {
                                for j in i + 1..n {
                                    if b.get(i, j) >= 0.1 {
                                        bonds.push(numbers(&[i as f64, j as f64, b.get(i, j)]));
                                    }
                                }
                            }
                        }
                        let blocks = Json::Arr(
                            (0..n)
                                .map(|i| {
                                    numbers(
                                        &(0..n)
                                            .map(|j| p.density_blocks.get(i, j))
                                            .collect::<Vec<f64>>(),
                                    )
                                })
                                .collect(),
                        );
                        obj(vec![
                            ("mulliken", numbers(&p.mulliken)),
                            ("core_charges", numbers(&p.core_charges)),
                            ("dipole_debye", numbers(&p.dipole.map(|v| v * DEBYE_PER_AU))),
                            ("mayer", Json::Arr(bonds)),
                            ("density_blocks", blocks),
                        ])
                    }
                    Err(e) => obj(vec![("error", text(&e.to_string()))]),
                },
            ));
        }
        out.push(obj(m));
    }
    Ok(obj(vec![
        ("frames", Json::Arr(out)),
        (
            "spinors",
            spinors.as_ref().map_or(Json::Null, |s| {
                obj(vec![
                    ("energies", numbers(&s.energies)),
                    ("occupations", numbers(&s.occupations)),
                ])
            }),
        ),
    ]))
}

/// The field of `"field"` for a frame: a real function (signed) or a density.
enum Field {
    Signed(Vec<f64>),
    Density(DensityTerms),
}

fn field_arg(r: &Json, wf: &Wavefunction, spinors: Option<&Spinors>) -> Res<Field> {
    let f = r.get("field").ok_or("\"field\" is missing")?;
    let kind = f.get("kind").and_then(Json::as_str).unwrap_or("orbital");
    let index = usize_of(f, "index", 0);
    match kind {
        "orbital" => {
            let set = match f.get("spin").and_then(Json::as_str).unwrap_or("alpha") {
                "beta" => wf.beta.as_ref().ok_or("the file has no beta orbitals")?,
                _ => &wf.alpha,
            };
            set.coefficients
                .get(index)
                .cloned()
                .map(Field::Signed)
                .ok_or_else(|| format!("no orbital {}", index + 1))
        }
        "density" => Ok(Field::Density(wf.density_terms(spinors))),
        "spinor" => {
            let s = spinors.ok_or("no spinors (the file <stem>_spinors.json) were given")?;
            if index >= s.occupations.len() {
                return Err(format!("no spinor {}", index + 1));
            }
            let pick = |v: &Vec<Vec<f64>>| v[index].clone();
            let part = f.get("part").and_then(Json::as_str).unwrap_or("abs2");
            Ok(match part {
                "re_alpha" => Field::Signed(pick(&s.alpha_re)),
                "im_alpha" => Field::Signed(pick(&s.alpha_im)),
                "re_beta" => Field::Signed(pick(&s.beta_re)),
                "im_beta" => Field::Signed(pick(&s.beta_im)),
                other => {
                    let mut t = DensityTerms::default();
                    let alpha = other == "abs2" || other == "abs2_alpha";
                    let beta = other == "abs2" || other == "abs2_beta";
                    if !alpha && !beta {
                        return Err(format!("unknown part of a spinor {other:?}"));
                    }
                    if alpha {
                        t.push(1.0, pick(&s.alpha_re));
                        t.push(1.0, pick(&s.alpha_im));
                    }
                    if beta {
                        t.push(1.0, pick(&s.beta_re));
                        t.push(1.0, pick(&s.beta_im));
                    }
                    Field::Density(t)
                }
            })
        }
        other => Err(format!("unknown field {other:?}")),
    }
}

fn mesh_json(mesh: &Mesh, colours: bool) -> (Json, Json) {
    let tri = b64::encode_f32(mesh.triangles.iter().flat_map(|t| {
        t.iter()
            .flat_map(|p| p.iter().copied())
            .collect::<Vec<f64>>()
    }));
    let col = if colours {
        text(&b64::encode_f32(
            mesh.colours.iter().flat_map(|c| c.iter().copied()),
        ))
    } else {
        Json::Null
    };
    (text(&tri), col)
}

fn grid_json(g: &Grid, scale: f64) -> Json {
    obj(vec![
        ("origin", numbers(&g.origin.map(|v| v * scale))),
        ("spacing", num(g.spacing * scale)),
        (
            "dims",
            Json::Arr(g.dims.iter().map(|&d| num(d as f64)).collect()),
        ),
    ])
}

/// The two surfaces `values = iso` and (signed) `values = -iso`, in the units of the grid.
fn surfaces(
    grid: &Grid,
    values: &[f64],
    iso: f64,
    signed: bool,
    colours: Option<&[f64]>,
    max_triangles: usize,
) -> Res<Json> {
    let pos =
        surface(grid, values, iso, true, colours, max_triangles).map_err(|e| e.to_string())?;
    let (p, pc) = mesh_json(&pos, colours.is_some());
    let mut m = vec![
        ("positive", p),
        ("positive_colours", pc),
        ("triangles", num(pos.triangles.len() as f64)),
    ];
    if signed {
        let neg = surface(grid, values, -iso, false, colours, max_triangles)
            .map_err(|e| e.to_string())?;
        let (n, nc) = mesh_json(&neg, colours.is_some());
        m.push(("negative", n));
        m.push(("negative_colours", nc));
        m.push(("negative_triangles", num(neg.triangles.len() as f64)));
    }
    Ok(obj(m))
}

/// `orbital_surface`: an orbital, a spinor part or the density of a frame on a grid, and its
/// isosurfaces (Angstrom).
pub fn orbital_surface(r: &Json) -> Res<Json> {
    let (frames, spinors) = frames_arg(r)?;
    let wf = frames.get(usize_of(r, "frame", 0)).ok_or("no such frame")?;
    if wf.shells.is_empty() {
        return Err("this frame has no basis".into());
    }
    let basis = BasisSet::new(&wf.gaussian_shells()).map_err(|e| e.to_string())?;
    let mut grid = Grid::around(
        &wf.coords_bohr,
        f64_of(r, "margin", 4.0),
        f64_of(r, "spacing", 0.25),
        usize_of(r, "max_points", 400_000),
    )
    .map_err(|e| e.to_string())?;
    let field = field_arg(r, wf, spinors.as_ref())?;
    let (values, signed) = match &field {
        Field::Signed(c) => (
            orbital_on_layers(&basis, c, &grid, 0..grid.dims[2]).map_err(|e| e.to_string())?,
            true,
        ),
        Field::Density(t) => (t.on_layers(&basis, &grid, 0..grid.dims[2]), false),
    };
    let iso = f64_of(r, "iso", if signed { 0.05 } else { 0.02 });
    // In Angstrom from here: the grid scaled, the values as they are.
    grid.origin = grid.origin.map(|v| v * BOHR_TO_ANGSTROM);
    grid.spacing *= BOHR_TO_ANGSTROM;
    let mut out = surfaces(
        &grid,
        &values,
        iso,
        signed,
        None,
        usize_of(r, "max_triangles", 400_000),
    )?;
    if let Json::Obj(m) = &mut out {
        m.push(("grid".into(), grid_json(&grid, 1.0)));
        m.push(("iso".into(), num(iso)));
        m.push((
            "largest".into(),
            num(values.iter().fold(0.0_f64, |a, v| a.max(v.abs()))),
        ));
    }
    Ok(out)
}

fn grid_arg(r: &Json) -> Res<Grid> {
    let g = r.get("grid").ok_or("\"grid\" is missing")?;
    let o = floats(g.get("origin").ok_or("the grid has no origin")?)?;
    let d = g
        .get("dims")
        .and_then(Json::as_array)
        .ok_or("the grid has no dims")?;
    let dims: Vec<usize> = d
        .iter()
        .map(|v| {
            v.as_usize()
                .ok_or_else(|| "a dimension is not a count".to_string())
        })
        .collect::<Res<_>>()?;
    match (&o[..], &dims[..]) {
        ([a, b, c], [x, y, z]) => Ok(Grid {
            origin: [*a, *b, *c],
            spacing: f64_of(g, "spacing", 0.0),
            dims: [*x, *y, *z],
        }),
        _ => Err("the grid needs three origins and three dims".into()),
    }
}

fn values_arg(r: &Json, key: &str) -> Res<Option<Vec<f64>>> {
    match r.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Str(s)) => b64::decode_f32(s).map(Some),
        Some(v) => floats(v).map(Some),
    }
}

/// The surfaces `values = iso` and (signed) `values = -iso` of a grid of step vectors (`grid`:
/// `origin`, `axes`, `dims`; the corners in the units of the grid).
fn axes_surfaces(r: &Json, g: &Json, values: &[f64]) -> Res<Json> {
    let origin = floats(g.get("origin").ok_or("the grid has no origin")?)?;
    let axes: Vec<Vec<f64>> = g
        .get("axes")
        .and_then(Json::as_array)
        .ok_or("the grid has no axes")?
        .iter()
        .map(floats)
        .collect::<Res<_>>()?;
    let dims: Vec<usize> = g
        .get("dims")
        .and_then(Json::as_array)
        .ok_or("the grid has no dims")?
        .iter()
        .map(|v| {
            v.as_usize()
                .ok_or_else(|| "a dimension is not a count".to_string())
        })
        .collect::<Res<_>>()?;
    let three = |v: &[f64]| -> Res<[f64; 3]> {
        match v {
            [a, b, c] => Ok([*a, *b, *c]),
            _ => Err("a vector of the grid is not three numbers".into()),
        }
    };
    let (origin, dims) = match (three(&origin), &dims[..]) {
        (Ok(o), [x, y, z]) => (o, [*x, *y, *z]),
        _ => return Err("the grid needs an origin and three dims".into()),
    };
    if axes.len() != 3 {
        return Err("the grid needs three axes".into());
    }
    let axes = [three(&axes[0])?, three(&axes[1])?, three(&axes[2])?];
    let iso = f64_of(r, "iso", 0.05);
    let max = usize_of(r, "max_triangles", 400_000);
    let one = |level: f64, above: bool| {
        mopt_descriptors::volumetric::surface_on_axes(origin, axes, dims, values, level, above, max)
            .map_err(|e| e.to_string())
    };
    let pos = one(iso, true)?;
    let (p, _) = mesh_json(&pos, false);
    let mut m = vec![
        ("positive", p),
        ("triangles", num(pos.triangles.len() as f64)),
    ];
    if r.get("signed").and_then(Json::as_bool).unwrap_or(false) {
        let neg = one(-iso, false)?;
        let (n, _) = mesh_json(&neg, false);
        m.push(("negative", n));
        m.push(("negative_triangles", num(neg.triangles.len() as f64)));
    }
    Ok(obj(m))
}

/// `isosurface`: the surfaces of values on a grid (`values`: base64 of 32-bit floats or a list),
/// with `colours` interpolated at the corners; a grid with `axes` (the step vectors of a cube
/// or VASP file) instead of a `spacing` has no colours.
pub fn isosurface(r: &Json) -> Res<Json> {
    if let Some(g) = r.get("grid").filter(|g| g.get("axes").is_some()) {
        let values = values_arg(r, "values")?.ok_or("\"values\" is missing")?;
        return axes_surfaces(r, g, &values);
    }
    let grid = grid_arg(r)?;
    let values = values_arg(r, "values")?.ok_or("\"values\" is missing")?;
    let colours = values_arg(r, "colours")?;
    let signed = r.get("signed").and_then(Json::as_bool).unwrap_or(false);
    surfaces(
        &grid,
        &values,
        f64_of(r, "iso", 0.05),
        signed,
        colours.as_deref(),
        usize_of(r, "max_triangles", 400_000),
    )
}

/// The fragments of a request with how they were chosen and the covalent bonds they cut:
/// `"fragments"` (lists of atom indices; the rest one more), else `"fragment_mode"` (auto,
/// molecules, groups, atoms; `mopt_chem::groups`); `x` in Angstrom.
pub fn fragmentation(
    r: &Json,
    z: &[u8],
    x: &[[f64; 3]],
) -> Res<(Vec<usize>, String, Vec<(usize, usize)>)> {
    let given = r
        .get("fragments")
        .and_then(Json::as_array)
        .is_some_and(|a| !a.is_empty());
    if given {
        let f = fragment_arg(r, z, x)?;
        let cut = groups::cut_bonds(z, x, &f);
        return Ok((f, "lists".into(), cut));
    }
    let word = r
        .get("fragment_mode")
        .and_then(Json::as_str)
        .unwrap_or("auto");
    let mode = FragmentMode::parse(word).ok_or_else(|| {
        format!("unknown fragment mode {word:?} (auto, molecules, groups, atoms)")
    })?;
    let charge = r.get("charge").and_then(Json::as_i64).unwrap_or(0);
    let f = groups::fragments(z, x, i32::try_from(charge).unwrap_or(0), mode)
        .map_err(|e| e.to_string())?;
    Ok((f.fragment_of, f.mode.word().to_string(), f.cut_bonds))
}

/// The fragments of a request (`"fragments"`: lists of atom indices; the rest one more), or
/// the molecules (atoms closer than 1.2 times the sum of their covalent radii).
pub fn fragment_arg(r: &Json, z: &[u8], x: &[[f64; 3]]) -> Res<Vec<usize>> {
    let lists: Vec<Vec<usize>> = match r.get("fragments").and_then(Json::as_array) {
        Some(a) if !a.is_empty() => a
            .iter()
            .map(|l| {
                l.as_array()
                    .ok_or("a fragment is a list of atoms")?
                    .iter()
                    .map(|v| v.as_usize().ok_or_else(|| "an atom index".to_string()))
                    .collect::<Res<Vec<usize>>>()
            })
            .collect::<Res<_>>()?,
        _ => return Ok(molecules(z, x)),
    };
    fragments_of_lists(z.len(), &lists).map_err(|e| e.to_string())
}

/// The molecules of atoms `z` at `x` (Angstrom).
pub fn molecules(z: &[u8], x: &[[f64; 3]]) -> Vec<usize> {
    components(z.len(), |i, j| {
        let d2: f64 = (0..3).map(|k| (x[i][k] - x[j][k]).powi(2)).sum();
        let r = 1.2 * (element::single_radius(z[i]) + element::single_radius(z[j]));
        i != j && d2 < r * r
    })
}

/// `igm`: the fields of IGM (atoms) or IGMH (`text`: a wavefunction) on a grid (Angstrom).
pub fn igm(r: &Json) -> Res<Json> {
    let loaded = if r.get("text").and_then(Json::as_str).is_some() {
        Some(frames_arg(r)?)
    } else {
        None
    };
    let (z, x_bohr, frame) = match &loaded {
        Some((frames, spinors)) => {
            let wf = frames.get(usize_of(r, "frame", 0)).ok_or("no such frame")?;
            (
                wf.atomic_numbers.clone(),
                wf.coords_bohr.clone(),
                Some((wf, spinors.as_ref())),
            )
        }
        None => {
            let (z, x) = atoms_arg(r)?;
            (z, bohr(&x), None)
        }
    };
    let x_ang: Vec<[f64; 3]> = x_bohr
        .iter()
        .map(|p| p.map(|v| v * BOHR_TO_ANGSTROM))
        .collect();
    let (fragment_of, mode, cut_bonds) = fragmentation(r, &z, &x_ang)?;
    let cutoff = match r.get("density_cutoff") {
        None | Some(Json::Null) => DensityCutoff::Auto,
        Some(Json::Num(v)) if *v > 0.0 => DensityCutoff::At(*v),
        Some(Json::Str(s)) => DensityCutoff::parse(s).map_err(|e| e.to_string())?,
        Some(_) => return Err("the density cutoff is auto, off or a positive number".into()),
    }
    .value(cut_bonds.len());
    let basis;
    let density;
    let wavefunction = match frame {
        Some((wf, spinors)) => {
            basis = BasisSet::new(&wf.gaussian_shells()).map_err(|e| e.to_string())?;
            density = wf.density_terms(spinors);
            if density.weights.is_empty() {
                return Err("the wavefunction has no occupied orbitals".into());
            }
            Some((&basis, &density))
        }
        None => None,
    };
    let free_atoms = match r.get("free_atoms").and_then(Json::as_str) {
        Some(word) => FreeAtoms::parse(word).map_err(|e| e.to_string())?,
        None => FreeAtoms::Fitted,
    };
    let mut model = Model::with_free_atoms(&z, &x_bohr, &fragment_of, wavefunction, free_atoms)
        .map_err(|e| e.to_string())?;
    // With the cutoff the cut bonds are left out whole: their pairs here, their cores below.
    if cutoff.is_some() {
        model = model.without_pairs(&cut_bonds).map_err(|e| e.to_string())?;
    }
    let grid = Grid::around(
        &x_bohr,
        f64_of(r, "margin", 2.5) / BOHR_TO_ANGSTROM,
        f64_of(r, "spacing", 0.2) / BOHR_TO_ANGSTROM,
        usize_of(r, "max_points", 300_000),
    )
    .map_err(|e| e.to_string())?;
    let mut f = model.grid(&grid).map_err(|e| e.to_string())?;
    let hidden = cutoff.map_or(0, |c| hide_bonding_regions(&mut f, c));
    // The points of dg_inter above 1e-3 a.u. by the sign of lambda_2 (attractive, repulsive).
    let (mut attractive, mut repulsive) = (0usize, 0usize);
    for (d, s) in f.dg_inter.iter().zip(&f.sign_l2_rho) {
        if *d > 1e-3 {
            if *s < 0.0 {
                attractive += 1;
            } else {
                repulsive += 1;
            }
        }
    }
    Ok(obj(vec![
        ("fragment_mode", text(&mode)),
        (
            "cut_bonds",
            Json::Arr(
                cut_bonds
                    .iter()
                    .map(|(a, b)| Json::Arr(vec![num(*a as f64), num(*b as f64)]))
                    .collect(),
            ),
        ),
        ("density_cutoff", cutoff.map_or(Json::Null, num)),
        ("hidden_points", num(hidden as f64)),
        ("attractive_points", num(attractive as f64)),
        ("repulsive_points", num(repulsive as f64)),
        (
            "kind",
            text(if model.is_hirshfeld() { "IGMH" } else { "IGM" }),
        ),
        ("free_atoms", text(free_atoms.word())),
        ("grid", grid_json(&grid, BOHR_TO_ANGSTROM)),
        (
            "fragments",
            Json::Arr(fragment_of.iter().map(|&v| num(v as f64)).collect()),
        ),
        (
            "dg_inter",
            text(&b64::encode_f32(f.dg_inter.iter().copied())),
        ),
        (
            "dg_intra",
            text(&b64::encode_f32(f.dg_intra.iter().copied())),
        ),
        (
            "sign_l2_rho",
            text(&b64::encode_f32(f.sign_l2_rho.iter().copied())),
        ),
        (
            "largest_dg_inter",
            num(f.dg_inter.iter().copied().fold(0.0, f64::max)),
        ),
    ]))
}

/// `walsh`: the orbital energies of every frame of a file (a scan) with the orbitals followed
/// from frame to frame by their overlaps.
pub fn walsh(r: &Json) -> Res<Json> {
    let (frames, _) = frames_arg(r)?;
    let beta = r.get("spin").and_then(Json::as_str) == Some("beta");
    let (tracks, worst) =
        mopt_descriptors::wavefunction::track_orbitals(&frames, beta).map_err(|e| e.to_string())?;
    let set = |w: &Wavefunction| {
        if beta {
            w.beta.clone().unwrap_or_default()
        } else {
            w.alpha.clone()
        }
    };
    let energies = Json::Arr(frames.iter().map(|w| numbers(&set(w).energies)).collect());
    let occupations = Json::Arr(
        frames
            .iter()
            .map(|w| numbers(&set(w).occupations))
            .collect(),
    );
    let tracks = Json::Arr(
        tracks
            .iter()
            .map(|t| {
                Json::Arr(
                    t.iter()
                        .map(|&k| {
                            if k == usize::MAX {
                                Json::Null
                            } else {
                                num(k as f64)
                            }
                        })
                        .collect(),
                )
            })
            .collect(),
    );
    Ok(obj(vec![
        ("energies", energies),
        ("occupations", occupations),
        ("tracks", tracks),
        ("smallest_overlap", numbers(&worst)),
    ]))
}

/// `geometry_descriptors`: shape, size, rings and the descriptors of the graph of the atoms.
pub fn geometry_descriptors(r: &Json) -> Res<Json> {
    let (z, x) = atoms_arg(r)?;
    let masses: Vec<f64> = z.iter().map(|&e| element::atomic_weight(e)).collect();
    let s = shape(&x, &masses).map_err(|e| e.to_string())?;
    let radii: Vec<f64> = z
        .iter()
        .map(|&e| bondi_radius_angstrom(e).unwrap_or_else(|| element::vdw_radius(e)))
        .collect();
    let points = usize_of(r, "points", 400);
    let (_, volume, _) = surface_and_volume(&x, &radii, 0.0, points).map_err(|e| e.to_string())?;
    let (sasa, _, per_atom) =
        surface_and_volume(&x, &radii, PROBE_RADIUS_ANGSTROM, points).map_err(|e| e.to_string())?;
    let mut m = vec![
        ("radius_of_gyration", num(s.radius_of_gyration)),
        ("principal_moments", numbers(&s.principal_moments)),
        ("gyration_eigenvalues", numbers(&s.gyration_eigenvalues)),
        ("asphericity", num(s.asphericity)),
        ("anisotropy", num(s.anisotropy)),
        ("volume", num(volume)),
        ("sasa", num(sasa)),
        ("sasa_atoms", numbers(&per_atom)),
    ];
    // The graph: rings and the descriptors of mopt-chem (when the atoms make a molecule).
    let charge = r.get("charge").and_then(Json::as_i64).unwrap_or(0);
    match perceive::from_geometry(&z, &x, i32::try_from(charge).unwrap_or(0)) {
        Ok(mol) => {
            let d = mopt_chem::descriptors::descriptors(&mol);
            m.push(("formula", text(&d.formula)));
            m.push(("logp", num(d.logp)));
            m.push(("molecular_weight", num(d.molecular_weight)));
            m.push(("rotatable_bonds", num(d.rotatable_bonds as f64)));
            m.push(("hbond_donors", num(d.hbond_donors as f64)));
            m.push(("hbond_acceptors", num(d.hbond_acceptors as f64)));
            m.push(("aromatic_rings", num(d.aromatic_rings as f64)));
            m.push((
                "bonds",
                Json::Arr(
                    mol.bonds
                        .iter()
                        .map(|b| {
                            obj(vec![
                                ("a", num(b.a as f64)),
                                ("b", num(b.b as f64)),
                                ("order", num(b.order.numeric())),
                            ])
                        })
                        .collect(),
                ),
            ));
            let info = mopt_chem::rings::RingInfo::new(&mol);
            let pos = bohr(&x);
            let st = Structure {
                positions: &pos,
                elements: &z,
                radii: None,
            };
            let rings = info
                .rings
                .iter()
                .map(|ring| {
                    let args = vec![ring.clone()];
                    let one = |name: &str| -> Json {
                        evaluate_named::<f64>(name, &st, &args)
                            .ok()
                            .and_then(|v| v.first().copied())
                            .map_or(Json::Null, num)
                    };
                    obj(vec![
                        (
                            "atoms",
                            Json::Arr(ring.iter().map(|&a| num(a as f64)).collect()),
                        ),
                        ("planarity", one("ring_planarity").scaled(BOHR_TO_ANGSTROM)),
                        ("homa", one("homa")),
                        ("cp_amplitude", one("cp_amplitude").scaled(BOHR_TO_ANGSTROM)),
                        (
                            "cp_theta",
                            if ring.len() == 6 {
                                one("cp_theta").scaled(180.0 / core::f64::consts::PI)
                            } else {
                                Json::Null
                            },
                        ),
                    ])
                })
                .collect();
            m.push(("rings", Json::Arr(rings)));
        }
        Err(e) => m.push(("graph_error", text(&e.to_string()))),
    }
    Ok(obj(m))
}

/// `descriptor`: one geometric descriptor of the registry of mopt-descriptors by name, with its
/// atom groups `args` (from 0) and default parameters; values in atomic units (Bohr, radians).
pub fn descriptor(r: &Json) -> Res<Json> {
    let (z, x) = atoms_arg(r)?;
    let name = r
        .get("name")
        .and_then(Json::as_str)
        .ok_or("\"name\" is missing")?;
    let args: Vec<Vec<usize>> = r
        .get("args")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .map(|a| {
            a.as_array()
                .ok_or("an argument is a list of atoms")?
                .iter()
                .map(|v| v.as_usize().ok_or_else(|| "an atom index".to_string()))
                .collect()
        })
        .collect::<Res<_>>()?;
    let pos = bohr(&x);
    let st = Structure {
        positions: &pos,
        elements: &z,
        radii: None,
    };
    let v = evaluate_named::<f64>(name, &st, &args).map_err(|e| e.to_string())?;
    Ok(obj(vec![("values", numbers(&v))]))
}

trait Scaled {
    fn scaled(self, f: f64) -> Json;
}

impl Scaled for Json {
    fn scaled(self, f: f64) -> Json {
        match self {
            Json::Num(v) => num(v * f),
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::call;
    use crate::json::parse;

    fn ok(req: &Json) -> Json {
        let out = parse(&call(&req.dump())).unwrap();
        assert_eq!(out.get("ok"), Some(&Json::Bool(true)), "{}", out.dump());
        out
    }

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
Sym= Ag
Ene= -0.578
Spin= Alpha
Occup= 2.0
 1 0.5489
 2 0.5489
Sym= B1u
Ene= 0.670
Spin= Alpha
Occup= 0.0
 1 1.2115
 2 -1.2115
";

    #[test]
    fn wavefunction_surfaces_and_igm() {
        let w = ok(&obj(vec![("op", text("wavefunction")), ("text", text(H2))]));
        let f = &w.get("frames").unwrap().as_array().unwrap()[0];
        assert_eq!(f.get("n_ao").unwrap().as_f64(), Some(2.0));
        let p = f.get("properties").unwrap();
        let q = floats(p.get("mulliken").unwrap()).unwrap();
        assert!(q.iter().all(|v| v.abs() < 1e-3), "{q:?}");
        // The bonding orbital: one positive surface; the antibonding: both signs.
        for (index, both) in [(0.0, false), (1.0, true)] {
            let s = ok(&obj(vec![
                ("op", text("orbital_surface")),
                ("text", text(H2)),
                (
                    "field",
                    obj(vec![("kind", text("orbital")), ("index", num(index))]),
                ),
                ("spacing", num(0.3)),
            ]));
            assert!(s.get("triangles").unwrap().as_f64().unwrap() > 50.0);
            let neg = s.get("negative_triangles").unwrap().as_f64().unwrap();
            assert_eq!(neg > 0.0, both, "{}", s.dump());
            let tri = b64::decode_f32(s.get("positive").unwrap().as_str().unwrap()).unwrap();
            assert_eq!(tri.len() % 9, 0);
        }
        let d = ok(&obj(vec![
            ("op", text("orbital_surface")),
            ("text", text(H2)),
            ("field", obj(vec![("kind", text("density"))])),
            ("iso", num(0.05)),
        ]));
        assert!(d.get("negative").is_none());
        // IGM of two H2 (atoms) and IGMH of the file (one molecule: no interaction).
        let x = |v: f64| numbers(&[0.0, 0.0, v]);
        let g = ok(&obj(vec![
            ("op", text("igm")),
            ("elements", Json::Arr(vec![text("H"); 4])),
            ("coords", Json::Arr(vec![x(0.0), x(0.74), x(2.74), x(3.48)])),
            ("spacing", num(0.25)),
        ]));
        assert_eq!(g.get("kind").unwrap().as_str(), Some("IGM"));
        assert!(g.get("largest_dg_inter").unwrap().as_f64().unwrap() > 1e-4);
        let frags = floats(g.get("fragments").unwrap()).unwrap();
        assert_eq!(frags, vec![0.0, 0.0, 1.0, 1.0]);
        // The free atoms: the fitted ones unless the request asks for Slater's rules. Two neon
        // atoms (for hydrogen both are the exact 1s density, so they would not differ).
        assert_eq!(g.get("free_atoms").unwrap().as_str(), Some("hf"));
        let neon = |atoms: Option<&str>| {
            let mut fields = vec![
                ("op", text("igm")),
                ("elements", Json::Arr(vec![text("Ne"); 2])),
                ("coords", Json::Arr(vec![x(0.0), x(3.1)])),
                ("spacing", num(0.25)),
            ];
            if let Some(word) = atoms {
                fields.push(("free_atoms", text(word)));
            }
            ok(&obj(fields))
        };
        let (gf, gs) = (neon(None), neon(Some("slater")));
        assert_eq!(gf.get("free_atoms").unwrap().as_str(), Some("hf"));
        assert_eq!(gs.get("free_atoms").unwrap().as_str(), Some("slater"));
        let (fitted, slater) = (
            gf.get("largest_dg_inter").unwrap().as_f64().unwrap(),
            gs.get("largest_dg_inter").unwrap().as_f64().unwrap(),
        );
        assert!(
            fitted > 0.0 && slater > 0.0 && (slater - fitted).abs() > 1e-3 * fitted,
            "{slater} {fitted}"
        );
        let gh = ok(&obj(vec![
            ("op", text("igm")),
            ("text", text(H2)),
            ("spacing", num(0.3)),
        ]));
        assert_eq!(gh.get("kind").unwrap().as_str(), Some("IGMH"));
        assert!(gh.get("largest_dg_inter").unwrap().as_f64().unwrap() < 1e-12);
        // An isosurface of the embedded field.
        let iso = ok(&obj(vec![
            ("op", text("isosurface")),
            ("grid", g.get("grid").unwrap().clone()),
            ("values", g.get("dg_inter").unwrap().clone()),
            ("colours", g.get("sign_l2_rho").unwrap().clone()),
            ("iso", num(1e-3)),
        ]));
        assert!(iso.get("triangles").unwrap().as_f64().unwrap() > 0.0);
        assert!(iso.get("positive_colours").unwrap().as_str().is_some());
    }

    /// The automatic fragments of one molecule: the rigid groups of salicylaldehyde (ring, CHO,
    /// OH), two bonds cut, their regions hidden by the default cutoff; `off` keeps them.
    #[test]
    fn automatic_fragments_of_one_molecule() {
        let e = ok(&obj(vec![
            ("op", text("embed")),
            ("smiles", text("O=Cc1ccccc1O")),
        ]));
        let mol = e.get("molecule").unwrap();
        let els: Vec<Json> = mol
            .get("atoms")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.get("z").cloned().unwrap_or(Json::Null))
            .collect();
        let req = |cutoff: Json| {
            obj(vec![
                ("op", text("igm")),
                ("elements", Json::Arr(els.clone())),
                ("coords", e.get("coords").unwrap().clone()),
                ("spacing", num(0.3)),
                ("density_cutoff", cutoff),
            ])
        };
        let g = ok(&req(Json::Null));
        assert_eq!(g.get("fragment_mode").unwrap().as_str(), Some("groups"));
        assert_eq!(g.get("cut_bonds").unwrap().as_array().unwrap().len(), 2);
        assert_eq!(g.get("density_cutoff").unwrap().as_f64(), Some(0.1));
        assert!(g.get("hidden_points").unwrap().as_f64().unwrap() > 0.0);
        let frags = floats(g.get("fragments").unwrap()).unwrap();
        assert_eq!(frags.iter().fold(0.0_f64, |a, b| a.max(*b)), 2.0);
        let off = ok(&req(text("off")));
        assert_eq!(off.get("density_cutoff"), Some(&Json::Null));
        assert!(
            off.get("largest_dg_inter").unwrap().as_f64().unwrap()
                > g.get("largest_dg_inter").unwrap().as_f64().unwrap()
        );
        let atoms = ok(&obj(vec![
            ("op", text("igm")),
            ("elements", Json::Arr(els.clone())),
            ("coords", e.get("coords").unwrap().clone()),
            ("spacing", num(0.3)),
            ("fragment_mode", text("atoms")),
        ]));
        assert_eq!(atoms.get("fragment_mode").unwrap().as_str(), Some("atoms"));
    }

    #[test]
    fn descriptors_of_benzene() {
        let mut elements = Vec::new();
        let mut coords = Vec::new();
        for k in 0..6 {
            let t = core::f64::consts::PI / 3.0 * f64::from(k);
            elements.push(text("C"));
            coords.push(numbers(&[1.39 * t.cos(), 1.39 * t.sin(), 0.0]));
        }
        for k in 0..6 {
            let t = core::f64::consts::PI / 3.0 * f64::from(k);
            elements.push(text("H"));
            coords.push(numbers(&[2.47 * t.cos(), 2.47 * t.sin(), 0.0]));
        }
        let d = ok(&obj(vec![
            ("op", text("geometry_descriptors")),
            ("elements", Json::Arr(elements.clone())),
            ("coords", Json::Arr(coords.clone())),
        ]));
        assert_eq!(d.get("formula").unwrap().as_str(), Some("C6H6"));
        let rings = d.get("rings").unwrap().as_array().unwrap();
        assert_eq!(rings.len(), 1);
        let homa = rings[0].get("homa").unwrap().as_f64().unwrap();
        assert!(homa > 0.9, "{homa}");
        assert!(rings[0].get("planarity").unwrap().as_f64().unwrap() < 1e-9);
        // A flat molecule: kappa^2 of a disc is 1/4.
        assert!((d.get("anisotropy").unwrap().as_f64().unwrap() - 0.25).abs() < 1e-6);
        let v = d.get("volume").unwrap().as_f64().unwrap();
        let a = d.get("sasa").unwrap().as_f64().unwrap();
        assert!(v > 60.0 && v < 110.0, "{v}");
        assert!(a > 150.0 && a < 300.0, "{a}");
        let one = ok(&obj(vec![
            ("op", text("descriptor")),
            ("name", text("ring_planarity")),
            ("elements", Json::Arr(elements)),
            ("coords", Json::Arr(coords)),
            (
                "args",
                Json::Arr(vec![Json::Arr((0..6).map(|k| num(f64::from(k))).collect())]),
            ),
        ]));
        assert!(floats(one.get("values").unwrap()).unwrap()[0].abs() < 1e-9);
    }
}
