//! The requests of the viewer of `moledit` on the files of other programs and on spectra (with
//! `mopt-descriptors`): any file read ([`read_file`]: outputs of Gaussian, ORCA, xtb and VASP,
//! cube, CHGCAR and LOCPOT grids), normal modes from a Hessian file and the structure shown
//! ([`modes_from_hessian`]), IR and Raman spectra from the modes of a file ([`spectrum`]) and
//! NMR spectra from its shieldings, the atoms grouped into classes of equivalent atoms of the
//! bond graph perceived by mopt-chem ([`nmr_spectrum`]). Positions in Angstrom; grids as base64
//! of little-endian 32-bit floats.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use mopt_chem::{element, perceive, BondOrder};
use mopt_descriptors::elements::BOHR_TO_ANGSTROM;
use mopt_descriptors::files::{self as reader, FileData};
use mopt_descriptors::graph::{refined_classes, BondKind};
use mopt_descriptors::programs::{modes_from_hessian as hessian_modes, ProgramOutput};
use mopt_descriptors::spectra::{self, Broadening, Shape, Spectrum, Vibrational};
use mopt_descriptors::wavefunction::Modes;

use crate::b64;
use crate::json::{num, obj, text, Json};
use crate::view::atoms_arg;

type Res<T> = Result<T, String>;

fn numbers(v: &[f64]) -> Json {
    Json::Arr(v.iter().map(|x| num(*x)).collect())
}

fn optional(v: &[Option<f64>]) -> Json {
    Json::Arr(v.iter().map(|x| x.map_or(Json::Null, num)).collect())
}

fn symbols(z: &[u8]) -> Json {
    Json::Arr(
        z.iter()
            .map(|&e| text(element::symbol(e).unwrap_or("X")))
            .collect(),
    )
}

fn points(x: &[[f64; 3]]) -> Json {
    Json::Arr(x.iter().map(|p| numbers(p)).collect())
}

fn modes_json(m: &Modes) -> Json {
    obj(vec![
        ("wavenumbers", numbers(&m.wavenumbers)),
        (
            "displacements",
            Json::Arr(m.displacements.iter().map(|d| numbers(d)).collect()),
        ),
        (
            "ir",
            m.ir_intensities.as_deref().map_or(Json::Null, numbers),
        ),
        (
            "raman",
            m.raman_activities.as_deref().map_or(Json::Null, numbers),
        ),
    ])
}

fn output_json(o: &ProgramOutput) -> Json {
    let frames = Json::Arr(
        o.frames
            .iter()
            .map(|f| {
                obj(vec![
                    ("elements", symbols(&f.atomic_numbers)),
                    ("coords", points(&f.coords)),
                    ("energy", f.energy.map_or(Json::Null, num)),
                ])
            })
            .collect(),
    );
    let orbitals = o.orbitals.as_ref().map_or(Json::Null, |e| {
        let set = |s: &[(f64, bool)]| {
            Json::Arr(
                s.iter()
                    .map(|(v, occ)| Json::Arr(vec![num(*v), Json::Bool(*occ)]))
                    .collect(),
            )
        };
        obj(vec![
            ("alpha", set(&e.alpha)),
            ("beta", e.beta.as_deref().map_or(Json::Null, set)),
        ])
    });
    obj(vec![
        ("kind", text("output")),
        ("program", text(&o.program)),
        ("frames", frames),
        ("cell", o.cell.map_or(Json::Null, |c| points(&c))),
        (
            "vibrations",
            o.vibrations.as_ref().map_or(Json::Null, |(f, m)| {
                let mut v = modes_json(m);
                if let Json::Obj(fields) = &mut v {
                    fields.push(("frame".into(), num(*f as f64)));
                }
                v
            }),
        ),
        (
            "shieldings",
            o.shieldings.as_ref().map_or(Json::Null, |(f, s)| {
                obj(vec![
                    ("frame", num(*f as f64)),
                    ("isotropic", optional(&s.isotropic)),
                    ("anisotropy", optional(&s.anisotropy)),
                ])
            }),
        ),
        (
            "charges",
            Json::Arr(
                o.charges
                    .iter()
                    .map(|(name, q)| obj(vec![("name", text(name)), ("values", numbers(q))]))
                    .collect(),
            ),
        ),
        ("orbitals", orbitals),
        (
            "hessian_order",
            o.hessian
                .as_ref()
                .map_or(Json::Null, |(n, _)| num(*n as f64)),
        ),
        (
            "charge_multiplicity",
            o.charge_multiplicity
                .map_or(Json::Null, |(q, m)| numbers(&[f64::from(q), f64::from(m)])),
        ),
        (
            "notes",
            Json::Arr(o.notes.iter().map(|n| text(n)).collect()),
        ),
    ])
}

/// `read_file`: the file `text` named `name` (module documentation): a wavefunction file gives
/// only `kind` (the page reads it with `wavefunction`), an output its frames, vibrations,
/// shieldings, charges and orbital energies, a grid its atoms, cell, grid and sets of values.
pub fn read_file(r: &Json) -> Res<Json> {
    let t = r
        .get("text")
        .and_then(Json::as_str)
        .ok_or("\"text\" (the file) is missing")?;
    let name = r.get("name").and_then(Json::as_str).unwrap_or("");
    let data = reader::read_file(name, t).map_err(|e| e.to_string())?;
    Ok(match data {
        FileData::Wavefunction(frames) => obj(vec![
            ("kind", text("wavefunction")),
            ("frames", num(frames.len() as f64)),
        ]),
        FileData::Output(o) => output_json(&o),
        FileData::Volume(v) => {
            let b = BOHR_TO_ANGSTROM;
            let sets = Json::Arr(
                v.sets
                    .iter()
                    .map(|(name, values)| {
                        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
                        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        obj(vec![
                            ("name", text(name)),
                            ("values", text(&b64::encode_f32(values.iter().copied()))),
                            ("min", num(lo)),
                            ("max", num(hi)),
                        ])
                    })
                    .collect(),
            );
            obj(vec![
                ("kind", text("volume")),
                ("format", text(&v.format)),
                ("title", text(&v.title)),
                ("unit", text(&v.unit)),
                ("elements", symbols(&v.atomic_numbers)),
                (
                    "coords",
                    points(
                        &v.coords_bohr
                            .iter()
                            .map(|p| p.map(|x| x * b))
                            .collect::<Vec<_>>(),
                    ),
                ),
                (
                    "cell",
                    v.cell_bohr
                        .map_or(Json::Null, |c| points(&c.map(|a| a.map(|x| x * b)))),
                ),
                (
                    "grid",
                    obj(vec![
                        ("origin", numbers(&v.origin.map(|x| x * b))),
                        ("axes", points(&v.axes.map(|a| a.map(|x| x * b)))),
                        (
                            "dims",
                            Json::Arr(v.dims.iter().map(|&d| num(d as f64)).collect()),
                        ),
                    ]),
                ),
                ("sets", sets),
            ])
        }
    })
}

/// `modes_from_hessian`: the normal modes of the Hessian of the file `text` (`name`; an ORCA
/// `.hess`, xtb's `hessian`) for the atoms `elements` at `coords` (Angstrom), with the standard
/// atomic weights of mopt-chem.
pub fn modes_from_hessian(r: &Json) -> Res<Json> {
    let t = r
        .get("text")
        .and_then(Json::as_str)
        .ok_or("\"text\" (the Hessian file) is missing")?;
    let name = r.get("name").and_then(Json::as_str).unwrap_or("");
    let (z, x) = atoms_arg(r)?;
    let (order, h) = match reader::read_file(name, t).map_err(|e| e.to_string())? {
        FileData::Output(ProgramOutput {
            hessian: Some(h), ..
        }) => h,
        _ => return Err("the file has no Hessian".into()),
    };
    if order != 3 * z.len() {
        return Err(format!(
            "a Hessian of {order} coordinates for {} atoms",
            z.len()
        ));
    }
    let masses: Vec<f64> = z.iter().map(|&e| element::atomic_weight(e)).collect();
    let m = hessian_modes(&h, &masses, &x).map_err(|e| e.to_string())?;
    Ok(modes_json(&m))
}

fn broadening(r: &Json, width: f64) -> Res<Broadening> {
    let shape = Shape::parse(
        r.get("shape")
            .and_then(Json::as_str)
            .unwrap_or("lorentzian"),
    )
    .map_err(|e| e.to_string())?;
    let range = match r.get("range").and_then(Json::as_array) {
        Some([a, b]) => Some((
            a.as_f64().ok_or("the range is two numbers")?,
            b.as_f64().ok_or("the range is two numbers")?,
        )),
        _ => None,
    };
    Ok(Broadening {
        shape,
        width: r.get("width").and_then(Json::as_f64).unwrap_or(width),
        points: r.get("points").and_then(Json::as_usize).unwrap_or(2000),
        range,
    })
}

fn floats(v: Option<&Json>) -> Res<Option<Vec<f64>>> {
    match v {
        None | Some(Json::Null) => Ok(None),
        Some(a) => a
            .as_array()
            .ok_or("a list of numbers is expected")?
            .iter()
            .map(|x| x.as_f64().ok_or_else(|| "not a number".to_string()))
            .collect::<Res<Vec<f64>>>()
            .map(Some),
    }
}

fn spectrum_json(s: &Spectrum, extra: Vec<(&str, Json)>) -> Json {
    let mut m = vec![
        ("title", text(&s.title)),
        ("x_label", text(&s.x_label)),
        ("y_label", text(&s.y_label)),
        ("reversed", Json::Bool(s.reversed)),
        (
            "sticks",
            Json::Arr(
                s.sticks
                    .iter()
                    .map(|st| {
                        obj(vec![
                            ("position", num(st.position)),
                            ("intensity", num(st.intensity)),
                            ("mode", st.mode.map_or(Json::Null, |k| num(k as f64))),
                            (
                                "atoms",
                                Json::Arr(st.atoms.iter().map(|&a| num(a as f64)).collect()),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("x", numbers(&s.x)),
        ("y", numbers(&s.y)),
        ("csv", text(&s.csv())),
        ("svg", text(&s.svg(720.0, 360.0))),
    ];
    m.extend(extra);
    obj(m)
}

/// `spectrum`: the IR (`kind` "ir") or Raman ("raman") spectrum of the modes `wavenumbers`
/// with `ir` or `raman`, scaled by `scale`, broadened (`shape`, `width` in cm^-1, `points`,
/// `range`): sticks, curve, CSV and SVG.
pub fn spectrum(r: &Json) -> Res<Json> {
    let kind = match r.get("kind").and_then(Json::as_str).unwrap_or("ir") {
        "ir" | "IR" => Vibrational::Ir,
        "raman" | "Raman" => Vibrational::Raman,
        other => return Err(format!("unknown spectrum {other:?} (ir, raman)")),
    };
    let wavenumbers = floats(r.get("wavenumbers"))?.ok_or("\"wavenumbers\" is missing")?;
    let n = wavenumbers.len();
    let modes = Modes {
        wavenumbers,
        displacements: vec![Vec::new(); n],
        ir_intensities: floats(r.get("ir"))?,
        raman_activities: floats(r.get("raman"))?,
    };
    let b = broadening(r, 10.0)?;
    let scale = r.get("scale").and_then(Json::as_f64).unwrap_or(1.0);
    let s = spectra::vibrational(&modes, kind, scale, &b).map_err(|e| e.to_string())?;
    Ok(spectrum_json(&s, Vec::new()))
}

/// The classes of equivalent atoms of `z` at `x` (Angstrom) by the bond graph mopt-chem
/// perceives (colour refinement of the elements and bond orders), or every atom its own class
/// with the reason.
pub fn equivalence_classes(z: &[u8], x: &[[f64; 3]], charge: i32) -> (Vec<usize>, Option<String>) {
    match perceive::from_geometry(z, x, charge) {
        Ok(mol) => {
            let mut adj: Vec<Vec<(usize, BondKind)>> = vec![Vec::new(); z.len()];
            for b in &mol.bonds {
                let kind = match b.order {
                    BondOrder::Single => BondKind::Single,
                    BondOrder::Double => BondKind::Double,
                    BondOrder::Triple => BondKind::Triple,
                    BondOrder::Aromatic => BondKind::Aromatic,
                    _ => BondKind::Other,
                };
                if b.a < z.len() && b.b < z.len() {
                    adj[b.a].push((b.b, kind));
                    adj[b.b].push((b.a, kind));
                }
            }
            let initial: Vec<u64> = z.iter().map(|&e| u64::from(e)).collect();
            (refined_classes(&adj, &initial), None)
        }
        Err(e) => (
            (0..z.len()).collect(),
            Some(format!(
                "the bond graph was not perceived ({e}): every atom is its own peak"
            )),
        ),
    }
}

/// `nmr_spectrum`: the NMR spectrum of the atoms of `element` from `shieldings` (ppm, one per
/// atom, null where none) of the atoms `elements` at `coords` (charge `charge`), with the
/// reference shielding `reference`, broadened (`shape`, `width` in ppm, `points`, `range`):
/// sticks with their atoms, the classes, curve, CSV and SVG.
pub fn nmr_spectrum(r: &Json) -> Res<Json> {
    let (z, x) = atoms_arg(r)?;
    let shieldings: Vec<Option<f64>> = r
        .get("shieldings")
        .and_then(Json::as_array)
        .ok_or("\"shieldings\" is missing")?
        .iter()
        .map(Json::as_f64)
        .collect();
    let el = r
        .get("element")
        .and_then(Json::as_str)
        .ok_or("\"element\" is missing")?;
    let e = element::atomic_number_any_case(el.trim())
        .filter(|&e| e > 0)
        .ok_or_else(|| format!("unknown element {el}"))?;
    let reference = r
        .get("reference")
        .and_then(Json::as_f64)
        .ok_or("\"reference\" (the shielding of the reference, ppm) is missing")?;
    let charge = r.get("charge").and_then(Json::as_i64).unwrap_or(0);
    let (classes, note) = equivalence_classes(&z, &x, i32::try_from(charge).unwrap_or(0));
    let b = broadening(r, 0.05)?;
    let s = spectra::nmr(&shieldings, &z, e, reference, &classes, &b).map_err(|e| e.to_string())?;
    Ok(spectrum_json(
        &s,
        vec![
            (
                "classes",
                Json::Arr(classes.iter().map(|&c| num(c as f64)).collect()),
            ),
            ("note", note.map_or(Json::Null, |n| text(&n))),
        ],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::call;
    use crate::json::parse;

    fn ok(req: &Json) -> Json {
        let out = parse(&call(&req.dump())).unwrap_or(Json::Null);
        assert_eq!(out.get("ok"), Some(&Json::Bool(true)), "{}", out.dump());
        out
    }

    /// A synthetic ORCA output of water (the layout of ORCA 5) with modes, IR, NMR.
    const ORCA: &str = "* O   R   C   A *
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  O      0.000000    0.000000    0.117300
  H      0.000000    0.757200   -0.469200
  H      0.000000   -0.757200   -0.469200

VIBRATIONAL FREQUENCIES
-----------------------
   0:         0.00 cm**-1
   1:         0.00 cm**-1
   2:         0.00 cm**-1
   3:         0.00 cm**-1
   4:         0.00 cm**-1
   5:         0.00 cm**-1
   6:      1647.63 cm**-1
   7:      3779.66 cm**-1
   8:      3903.14 cm**-1

NORMAL MODES
------------
                  0          1          2          3          4          5          6          7          8
      0       0.0        0.0        0.0        0.0        0.0        0.0        0.0        0.0        0.0
      1       0.0        0.0        0.0        0.0        0.0        0.0        0.0        0.0        0.07
      2       0.0        0.0        0.0        0.0        0.0        0.0        0.07      -0.05       0.0
      3       0.0        0.0        0.0        0.0        0.0        0.0        0.0        0.0        0.0
      4       0.0        0.0        0.0        0.0        0.0        0.0       -0.43       0.59      -0.56
      5       0.0        0.0        0.0        0.0        0.0        0.0       -0.56       0.39      -0.43
      6       0.0        0.0        0.0        0.0        0.0        0.0        0.0        0.0        0.0
      7       0.0        0.0        0.0        0.0        0.0        0.0        0.43      -0.59      -0.56
      8       0.0        0.0        0.0        0.0        0.0        0.0       -0.56       0.39       0.43

IR SPECTRUM
-----------
 Mode   freq       eps      Int      T**2         TX        TY        TZ
       cm**-1   L/(mol*cm) km/mol    a.u.
----------------------------------------------------------------------------
  6:   1647.63   0.012000   62.39  0.004500  ( 0.000000  0.000000 -0.067580)
  7:   3779.66   0.001000    4.10  0.000300  ( 0.000000  0.000000  0.017300)
  8:   3903.14   0.004000   20.80  0.001600  ( 0.000000  0.040000  0.000000)

CHEMICAL SHIELDING SUMMARY (ppm)
--------------------------------
  Nucleus  Element    Isotropic     Anisotropy
  -------  -------  ------------   ------------
      0       O          328.100         50.200
      1       H           30.900         18.000
      2       H           30.900         18.000

";

    #[test]
    fn an_output_its_spectra_and_a_hessian() {
        let r = ok(&obj(vec![
            ("op", text("read_file")),
            ("name", text("water.out")),
            ("text", text(ORCA)),
        ]));
        assert_eq!(r.get("kind").and_then(Json::as_str), Some("output"));
        let v = r.get("vibrations").unwrap_or(&Json::Null);
        let w = v.get("wavenumbers").cloned().unwrap_or(Json::Null);
        let ir = v.get("ir").cloned().unwrap_or(Json::Null);
        let s = ok(&obj(vec![
            ("op", text("spectrum")),
            ("kind", text("ir")),
            ("wavenumbers", w),
            ("ir", ir),
            ("scale", num(0.95)),
            ("width", num(20.0)),
        ]));
        let sticks = s.get("sticks").and_then(Json::as_array).unwrap_or(&[]);
        assert_eq!(sticks.len(), 3);
        assert_eq!(sticks[0].get("mode").and_then(Json::as_usize), Some(0));
        assert!(s
            .get("svg")
            .and_then(Json::as_str)
            .is_some_and(|t| t.starts_with("<svg")));
        // NMR of the two equivalent hydrogens: one peak of two atoms.
        let sh = r
            .get("shieldings")
            .and_then(|x| x.get("isotropic"))
            .cloned();
        let f = &r.get("frames").and_then(Json::as_array).unwrap_or(&[])[0];
        let n = ok(&obj(vec![
            ("op", text("nmr_spectrum")),
            ("elements", f.get("elements").cloned().unwrap_or(Json::Null)),
            ("coords", f.get("coords").cloned().unwrap_or(Json::Null)),
            ("shieldings", sh.unwrap_or(Json::Null)),
            ("element", text("H")),
            ("reference", num(31.8)),
        ]));
        let st = n.get("sticks").and_then(Json::as_array).unwrap_or(&[]);
        assert_eq!(st.len(), 1);
        assert_eq!(st[0].get("intensity").and_then(Json::as_f64), Some(2.0));
        assert!((st[0].get("position").and_then(Json::as_f64).unwrap_or(0.0) - 0.9).abs() < 1e-9);
        // A Hessian of xtb for these atoms: modes.
        let mut h = String::from("$hessian\n");
        for i in 0..9 {
            for j in 0..9 {
                h.push_str(if i == j { " 0.5" } else { " 0.0" });
            }
            h.push('\n');
        }
        let m = ok(&obj(vec![
            ("op", text("modes_from_hessian")),
            ("name", text("hessian")),
            ("text", text(&h)),
            ("elements", f.get("elements").cloned().unwrap_or(Json::Null)),
            ("coords", f.get("coords").cloned().unwrap_or(Json::Null)),
        ]));
        assert_eq!(
            m.get("wavenumbers")
                .and_then(Json::as_array)
                .map(<[Json]>::len),
            Some(3)
        );
    }

    #[test]
    fn a_cube_and_its_surface_on_oblique_axes() {
        let n = 12;
        let mut t = String::from("c\nc\n    1    0.0 0.0 0.0\n");
        t.push_str(&format!(
            "{n} 0.3 0.0 0.0\n{n} 0.1 0.3 0.0\n{n} 0.0 0.0 0.3\n"
        ));
        t.push_str("  1 1.0 1.6 1.8 1.6\n");
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let p = [
                        0.3 * i as f64 + 0.1 * j as f64 - 1.6,
                        0.3 * j as f64 - 1.8,
                        0.3 * k as f64 - 1.6,
                    ];
                    let v = (-(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])).exp();
                    t.push_str(&format!(" {v:.6E}\n"));
                }
            }
        }
        let r = ok(&obj(vec![
            ("op", text("read_file")),
            ("name", text("x.cube")),
            ("text", text(&t)),
        ]));
        assert_eq!(r.get("kind").and_then(Json::as_str), Some("volume"));
        let set = &r.get("sets").and_then(Json::as_array).unwrap_or(&[])[0];
        let s = ok(&obj(vec![
            ("op", text("isosurface")),
            ("grid", r.get("grid").cloned().unwrap_or(Json::Null)),
            ("values", set.get("values").cloned().unwrap_or(Json::Null)),
            ("iso", num(0.5)),
        ]));
        assert!(s.get("triangles").and_then(Json::as_f64).unwrap_or(0.0) > 20.0);
    }
}
