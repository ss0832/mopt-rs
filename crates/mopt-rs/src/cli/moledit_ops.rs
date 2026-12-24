//! What `moledit` computes on the command side: a structure from SMILES, the structure edits
//! and the UFF relaxation of the chemistry layer (`mopt-chem`, the code the page runs as
//! WebAssembly, so that the command and the page give the same structures), descriptors of the
//! graph and the geometry, charges (g-xTB, its EEQ-BC model, EEQ of DFT-D4), the wavefunction
//! of a Molden or fchk file, and the grids of IGM and IGMH (`mopt-descriptors`, in parallel over
//! the layers of the grid).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::path::Path;

use rayon::prelude::*;

use mopt_chem::build::{embed_with, EmbedOptions};
use mopt_chem::edit::{self, CoordinationGeometry, EditOptions, EditResult, Structure};
use mopt_chem::fragments::Fragment;
use mopt_chem::groups::{self, FragmentMode};
use mopt_chem::uff::{self, RelaxOptions};
use mopt_chem::{element, perceive, smiles, BondOrder, ChemError};
use mopt_descriptors::elements::{bondi_radius_angstrom, BOHR_TO_ANGSTROM, PROBE_RADIUS_ANGSTROM};
use mopt_descriptors::field::{BasisSet, Grid};
use mopt_descriptors::igm::{
    assemble, components, fragments_of_lists, hide_bonding_regions, DensityCutoff, FreeAtoms,
    IgmGrid, Model,
};
use mopt_descriptors::shape::{shape, surface_and_volume};
use mopt_descriptors::wavefunction::{self as wfn, Spinors, Wavefunction};
use mopt_descriptors::{evaluate_named, Structure as DescriptorStructure};

use crate::core_infra::json::JsonValue;
use crate::domain::{Element, MolecularSystem, SpinCharge};
use crate::error::{MoptError, MoptResult};
use crate::pes::registry::{CalculatorOptions, CalculatorRegistry};

/// A structure of the editor: elements and positions (Angstrom).
#[derive(Debug, Clone, PartialEq)]
pub struct Atoms {
    /// Atomic numbers.
    pub z: Vec<u8>,
    /// Positions (Angstrom).
    pub coords: Vec<[f64; 3]>,
    /// The comment line.
    pub comment: String,
}

impl Atoms {
    /// The structure as XYZ text.
    pub fn xyz(&self) -> String {
        let mut s = format!("{}\n{}\n", self.z.len(), self.comment.replace('\n', " "));
        for (z, p) in self.z.iter().zip(&self.coords) {
            s.push_str(&format!(
                "{:<3} {:>16.10} {:>16.10} {:>16.10}\n",
                element::symbol(*z).unwrap_or("X"),
                p[0],
                p[1],
                p[2]
            ));
        }
        s
    }

    /// The atoms of a system of mopt-rs.
    pub fn of_system(sys: &MolecularSystem) -> Self {
        let flat = sys.coords_flat_bohr();
        Self {
            z: sys.elements.iter().map(|e| e.atomic_number()).collect(),
            coords: (0..sys.n_atoms())
                .map(|a| {
                    [
                        flat[3 * a] * BOHR_TO_ANGSTROM,
                        flat[3 * a + 1] * BOHR_TO_ANGSTROM,
                        flat[3 * a + 2] * BOHR_TO_ANGSTROM,
                    ]
                })
                .collect(),
            comment: sys.comment.clone(),
        }
    }

    /// A system of mopt-rs with the state `sc`.
    pub fn system(&self, sc: SpinCharge) -> MoptResult<MolecularSystem> {
        let elements = self
            .z
            .iter()
            .map(|&z| Element::from_atomic_number(z))
            .collect::<MoptResult<Vec<_>>>()?;
        let flat = faer::Col::from_fn(3 * self.z.len(), |k| {
            self.coords[k / 3][k % 3] / BOHR_TO_ANGSTROM
        });
        let mut sys = MolecularSystem::from_flat_bohr(elements, &flat, sc, None)?;
        sys.comment.clone_from(&self.comment);
        Ok(sys)
    }
}

fn chem(e: ChemError) -> MoptError {
    MoptError::calc(format!("mopt-chem: {e}"))
}

/// The structure of `text` (SMILES) in 3D with its graph: the build of mopt-chem relaxed with
/// UFF (the `embed` request of the page); the UFF energy (kcal/mol).
pub fn smiles_structure(text: &str, seed: u64) -> MoptResult<(Structure, f64)> {
    let mol = smiles::parse(text.trim()).map_err(chem)?;
    let e = embed_with(
        &mol,
        &EmbedOptions {
            seed,
            relax: true,
            ..EmbedOptions::default()
        },
    )
    .map_err(chem)?;
    Ok((
        Structure::new(e.molecule, e.coords).map_err(chem)?,
        e.energy,
    ))
}

/// [`smiles_structure`] as atoms (the comment names the SMILES and the energy, or is the line
/// `charge multiplicity` of a charged or open-shell molecule: [`state_comment`]).
pub fn from_smiles(text: &str, seed: u64) -> MoptResult<(Atoms, f64)> {
    let (s, energy) = smiles_structure(text, seed)?;
    let comment = format!("{} (moledit smiles, UFF {energy:.4} kcal/mol)", text.trim());
    let z: Vec<u8> = s.molecule.atoms.iter().map(|a| a.z).collect();
    let comment = state_comment(&z, i64::from(s.molecule.total_charge()), None, comment);
    Ok((atoms_of(&s, comment), energy))
}

/// The comment line of a structure that `moledit` writes: the line `charge multiplicity`, from
/// which every command reads the state, where the structure is charged or has an odd number of
/// electrons (or `multiplicity` is not 1), else `comment` (a neutral singlet, the state of a file
/// without that line). `multiplicity` is taken where it fits the number of electrons; otherwise
/// (or without it) a doublet for an odd number and a singlet for an even one.
pub fn state_comment(z: &[u8], charge: i64, multiplicity: Option<i64>, comment: String) -> String {
    let electrons: i64 = z.iter().map(|&x| i64::from(x)).sum::<i64>() - charge;
    let odd = electrons.rem_euclid(2);
    let m = multiplicity
        .filter(|&m| m >= 1 && (m - 1).rem_euclid(2) == odd)
        .unwrap_or(if odd == 1 { 2 } else { 1 });
    if charge == 0 && m == 1 {
        comment
    } else {
        format!("{charge} {m}")
    }
}

/// The graph of `atoms` (bond orders and charges perceived from the geometry, total charge
/// `charge`) with their positions: the `perceive` request of the page.
pub fn structure(atoms: &Atoms, charge: i32) -> MoptResult<Structure> {
    let mol = perceive::from_geometry(&atoms.z, &atoms.coords, charge).map_err(chem)?;
    Structure::new(mol, atoms.coords.clone()).map_err(chem)
}

/// The settings of an edit (the arguments of the `edit` request of the page).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EditRequest {
    /// The operation: replace, delete, insert, contract, resize, excise, ligand.
    pub operation: String,
    /// The selected atoms (from 0).
    pub target: Vec<usize>,
    /// The fragment (a built-in name or a SMILES with ports); empty: none.
    pub fragment: String,
    /// Delete: cap the cut bonds with hydrogens.
    pub caps: bool,
    /// Excise: the order of the new bond.
    pub order: String,
    /// Ligand: the centre.
    pub center: Option<usize>,
    /// Ligand: atoms of the ligands to remove.
    pub remove: Vec<usize>,
    /// Ligand: the fragments to bind.
    pub add: Vec<String>,
    /// Ligand: the coordination geometry.
    pub geometry: String,
    /// Ligand: sites left empty.
    pub vacant: usize,
    /// Relax with UFF after the edit.
    pub relax: bool,
    /// Atoms held in the relaxation.
    pub frozen: Vec<usize>,
    /// The seed.
    pub seed: u64,
}

fn fragment(text: &str) -> MoptResult<Fragment> {
    Fragment::named_or_smiles(text.trim()).map_err(chem)
}

/// Run the edit `r` on `s` (the functions of `mopt_chem::edit`).
pub fn run_edit(s: &Structure, r: &EditRequest) -> MoptResult<EditResult> {
    let o = EditOptions {
        relax: r.relax,
        frozen: r.frozen.clone(),
        seed: r.seed,
        ..EditOptions::default()
    };
    let need_fragment = || {
        if r.fragment.trim().is_empty() {
            Err(MoptError::parse(format!(
                "moledit edit {}: give --fragment (a name such as methyl, phenyl, methylene, or a \
                 SMILES with ports [*:1])",
                r.operation
            )))
        } else {
            fragment(&r.fragment)
        }
    };
    let need_target = || {
        if r.target.is_empty() {
            Err(MoptError::parse(format!(
                "moledit edit {}: give --target (atoms from 1)",
                r.operation
            )))
        } else {
            Ok(r.target.clone())
        }
    };
    let out = match r.operation.as_str() {
        "replace" => edit::replace(s, &need_target()?, &need_fragment()?, &o),
        "delete" => edit::delete(s, &need_target()?, r.caps, &o),
        "insert" => {
            let t = need_target()?;
            let [left, right] = t[..] else {
                return Err(MoptError::parse(
                    "moledit edit insert: --target names the two atoms of the bond",
                ));
            };
            let f = if r.fragment.trim().is_empty() {
                fragment("methylene")?
            } else {
                fragment(&r.fragment)?
            };
            edit::insert(s, left, right, &f, &o)
        }
        "contract" => {
            let f = if r.fragment.trim().is_empty() {
                None
            } else {
                Some(fragment(&r.fragment)?)
            };
            edit::contract(s, &need_target()?, f.as_ref(), &o)
        }
        "resize" => edit::resize(s, &need_target()?, &need_fragment()?, &o),
        "excise" => {
            let order = if r.order.trim().is_empty() {
                BondOrder::Single
            } else {
                BondOrder::from_name(r.order.trim()).ok_or_else(|| {
                    MoptError::parse(format!("moledit edit excise: no bond order '{}'", r.order))
                })?
            };
            edit::excise(s, &need_target()?, order, &o)
        }
        "ligand" => {
            let center = r.center.ok_or_else(|| {
                MoptError::parse("moledit edit ligand: give --center (the metal, from 1)")
            })?;
            let geometry = CoordinationGeometry::from_name(&r.geometry).ok_or_else(|| {
                MoptError::parse(format!(
                    "moledit edit ligand: no coordination geometry '{}' (linear, \
                     trigonal-planar, tetrahedral, square-planar, trigonal-bipyramidal, \
                     octahedral)",
                    r.geometry
                ))
            })?;
            let add = r
                .add
                .iter()
                .map(|f| fragment(f))
                .collect::<MoptResult<Vec<_>>>()?;
            edit::ligand(s, center, &r.remove, &add, &geometry, r.vacant, &o)
        }
        other => {
            return Err(MoptError::parse(format!(
                "moledit edit: no operation '{other}' (replace, delete, insert, contract, resize, \
                 excise, ligand)"
            )))
        }
    };
    out.map_err(chem)
}

/// The atoms of an edited structure.
pub fn atoms_of(s: &Structure, comment: String) -> Atoms {
    Atoms {
        z: s.molecule.atoms.iter().map(|a| a.z).collect(),
        coords: s.coords.clone(),
        comment,
    }
}

/// Relax `s` with UFF, the atoms `frozen` held (the `relax` request of the page).
pub fn relax(s: &Structure, frozen: &[usize], max_iterations: usize) -> MoptResult<uff::Relaxed> {
    uff::relax(
        &s.molecule,
        &s.coords,
        &RelaxOptions {
            max_iterations,
            gradient_tolerance: 0.01,
            frozen: frozen.to_vec(),
            ..RelaxOptions::default()
        },
    )
    .map_err(chem)
}

fn number(x: f64) -> JsonValue {
    JsonValue::Number(x)
}

fn numbers(v: &[f64]) -> JsonValue {
    JsonValue::Array(v.iter().map(|x| JsonValue::Number(*x)).collect())
}

/// The descriptors of `atoms` (those of the descriptor panel of the page, the request
/// `geometry_descriptors`): shape, size, and, when a graph is perceived, the descriptors of
/// mopt-chem and the rings with HOMA, planarity and puckering.
pub fn descriptors(atoms: &Atoms, charge: i32) -> MoptResult<JsonValue> {
    let masses: Vec<f64> = atoms.z.iter().map(|&e| element::atomic_weight(e)).collect();
    let s = shape(&atoms.coords, &masses).map_err(|e| MoptError::calc(e.to_string()))?;
    let radii: Vec<f64> = atoms
        .z
        .iter()
        .map(|&e| bondi_radius_angstrom(e).unwrap_or_else(|| element::vdw_radius(e)))
        .collect();
    let (_, volume, _) = surface_and_volume(&atoms.coords, &radii, 0.0, 400)
        .map_err(|e| MoptError::calc(e.to_string()))?;
    let (sasa, _, _) = surface_and_volume(&atoms.coords, &radii, PROBE_RADIUS_ANGSTROM, 400)
        .map_err(|e| MoptError::calc(e.to_string()))?;
    let mut m = BTreeMap::new();
    m.insert("radius_of_gyration".into(), number(s.radius_of_gyration));
    m.insert("principal_moments".into(), numbers(&s.principal_moments));
    m.insert("asphericity".into(), number(s.asphericity));
    m.insert("anisotropy".into(), number(s.anisotropy));
    m.insert("volume".into(), number(volume));
    m.insert("sasa".into(), number(sasa));
    match perceive::from_geometry(&atoms.z, &atoms.coords, charge) {
        Ok(mol) => {
            let d = mopt_chem::descriptors::descriptors(&mol);
            m.insert("formula".into(), JsonValue::String(d.formula.clone()));
            m.insert("logp".into(), number(d.logp));
            m.insert("molecular_weight".into(), number(d.molecular_weight));
            m.insert("rotatable_bonds".into(), number(d.rotatable_bonds as f64));
            m.insert("hbond_donors".into(), number(d.hbond_donors as f64));
            m.insert("hbond_acceptors".into(), number(d.hbond_acceptors as f64));
            m.insert("aromatic_rings".into(), number(d.aromatic_rings as f64));
            let info = mopt_chem::rings::RingInfo::new(&mol);
            let pos: Vec<[f64; 3]> = atoms
                .coords
                .iter()
                .map(|p| p.map(|v| v / BOHR_TO_ANGSTROM))
                .collect();
            let st = DescriptorStructure {
                positions: &pos,
                elements: &atoms.z,
                radii: None,
            };
            let rings = info
                .rings
                .iter()
                .map(|ring| {
                    let args = vec![ring.clone()];
                    let one = |name: &str, scale: f64| -> JsonValue {
                        evaluate_named::<f64>(name, &st, &args)
                            .ok()
                            .and_then(|v| v.first().copied())
                            .map_or(JsonValue::Null, |v| number(v * scale))
                    };
                    let mut r = BTreeMap::new();
                    r.insert(
                        "atoms".into(),
                        JsonValue::Array(ring.iter().map(|&a| number(a as f64 + 1.0)).collect()),
                    );
                    r.insert("planarity".into(), one("ring_planarity", BOHR_TO_ANGSTROM));
                    r.insert("homa".into(), one("homa", 1.0));
                    r.insert("cp_amplitude".into(), one("cp_amplitude", BOHR_TO_ANGSTROM));
                    if ring.len() == 6 {
                        r.insert(
                            "cp_theta".into(),
                            one("cp_theta", 180.0 / std::f64::consts::PI),
                        );
                    }
                    JsonValue::Object(r)
                })
                .collect();
            m.insert("rings".into(), JsonValue::Array(rings));
        }
        Err(e) => {
            m.insert("graph_error".into(), JsonValue::String(e.to_string()));
        }
    }
    Ok(JsonValue::Object(m))
}

/// The molecules of `atoms` (atoms closer than 1.2 times the sum of their single-bond covalent
/// radii are joined), as the page finds them.
pub fn molecules(atoms: &Atoms) -> Vec<usize> {
    let (z, x) = (&atoms.z, &atoms.coords);
    components(z.len(), |i, j| {
        let d2: f64 = (0..3).map(|k| (x[i][k] - x[j][k]).powi(2)).sum();
        let r = 1.2 * (element::single_radius(z[i]) + element::single_radius(z[j]));
        i != j && d2 < r * r
    })
}

/// A wavefunction file with its text (to embed in the page) and its frames.
#[derive(Debug, Clone)]
pub struct WavefunctionFile {
    /// The file name.
    pub name: String,
    /// Its text.
    pub text: String,
    /// The frames.
    pub frames: Vec<Wavefunction>,
    /// The text of the spinors (`<stem>_spinors.json`) when given.
    pub spinors_text: Option<String>,
}

/// Read a Molden or fchk file, and the spinors beside it (`spinors`, else `<stem>_spinors.json`
/// when it exists).
pub fn read_wavefunction(path: &Path, spinors: Option<&Path>) -> MoptResult<WavefunctionFile> {
    let read =
        |p: &Path| std::fs::read_to_string(p).map_err(|e| MoptError::from(e).context(p.display()));
    let text = read(path)?;
    let frames =
        wfn::read(&text).map_err(|e| MoptError::parse(format!("{}: {e}", path.display())))?;
    let beside = path
        .file_stem()
        .map(|s| path.with_file_name(format!("{}_spinors.json", s.to_string_lossy())));
    let spinors_path = spinors
        .map(Path::to_path_buf)
        .or_else(|| beside.filter(|p| p.is_file()));
    let spinors_text = match spinors_path {
        Some(p) => Some(read(&p)?),
        None => None,
    };
    Ok(WavefunctionFile {
        name: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        text,
        frames,
        spinors_text,
    })
}

/// The spinors of the JSON file of mopt-rs for `wf` (coefficients in the order of the Molden
/// file).
pub fn spinors_of(text: &str, wf: &Wavefunction) -> MoptResult<Spinors> {
    let doc = JsonValue::parse(text)?;
    let floats = |v: &JsonValue| -> MoptResult<Vec<f64>> {
        v.as_array()
            .ok_or_else(|| MoptError::parse("spinors: a list of numbers is expected"))?
            .iter()
            .map(|x| {
                x.as_f64()
                    .ok_or_else(|| MoptError::parse("spinors: not a number"))
            })
            .collect()
    };
    let part = |key: &str| -> MoptResult<Vec<Vec<f64>>> {
        doc.get(key)
            .and_then(JsonValue::as_array)
            .ok_or_else(|| MoptError::parse(format!("spinors: no \"{key}\"")))?
            .iter()
            .map(|c| {
                wf.from_file_order(&floats(c)?)
                    .map_err(|e| MoptError::parse(format!("spinors: {e}")))
            })
            .collect()
    };
    let get = |key: &str| {
        doc.get(key)
            .ok_or_else(|| MoptError::parse(format!("spinors: no \"{key}\"")))
    };
    Ok(Spinors {
        energies: floats(get("energies_hartree")?)?,
        occupations: floats(get("occupations")?)?,
        alpha_re: part("alpha_real")?,
        alpha_im: part("alpha_imaginary")?,
        beta_re: part("beta_real")?,
        beta_im: part("beta_imaginary")?,
    })
}

/// The settings of the IGM grid.
#[derive(Debug, Clone, PartialEq)]
pub struct IgmSettings {
    /// Lists of atoms (from 0) of the fragments; empty: those of [`Self::mode`].
    pub fragments: Vec<Vec<usize>>,
    /// How the fragments are chosen without lists (`mopt_chem::groups`).
    pub mode: FragmentMode,
    /// Where the bonding regions denser than a cutoff are hidden.
    pub density_cutoff: DensityCutoff,
    /// The spacing (Angstrom).
    pub spacing: f64,
    /// The margin around the atoms (Angstrom).
    pub margin: f64,
    /// The most points.
    pub max_points: usize,
    /// The free atoms (of IGM, and of the weights of IGMH).
    pub free_atoms: FreeAtoms,
}

/// How the fragments of an IGM grid were chosen.
#[derive(Debug, Clone, PartialEq)]
pub struct IgmFragments {
    /// The fragment of every atom.
    pub fragment_of: Vec<usize>,
    /// `molecules`, `groups`, `atoms` or `lists`.
    pub mode: String,
    /// The covalent bonds between fragments (atoms from 0).
    pub cut_bonds: Vec<(usize, usize)>,
    /// The density cutoff of the bonding regions (a.u.), if any.
    pub density_cutoff: Option<f64>,
    /// The points hidden by it.
    pub hidden: usize,
}

impl IgmFragments {
    /// One line on the fragments, the bonds cut and the cutoff.
    pub fn note(&self) -> String {
        let count = self.fragment_of.iter().max().map_or(0, |m| m + 1);
        let bonds: Vec<String> = self
            .cut_bonds
            .iter()
            .map(|(a, b)| format!("{}-{}", a + 1, b + 1))
            .collect();
        format!(
            "{count} fragments ({}), {}{}",
            self.mode,
            if bonds.is_empty() {
                "no covalent bond cut".to_string()
            } else {
                format!("bonds cut {}", bonds.join(" "))
            },
            match self.density_cutoff {
                Some(c) => format!(
                    ", bonding regions above {c} a.u. hidden ({} points) and the atom pairs of \
                     the cut bonds left out of dg_inter",
                    self.hidden
                ),
                None => String::new(),
            }
        )
    }
}

/// The fragments of `atoms` by `settings` (lists, or a mode of `mopt_chem::groups`).
pub fn igm_fragments(
    atoms: &Atoms,
    settings: &IgmSettings,
    charge: i32,
) -> MoptResult<IgmFragments> {
    let (fragment_of, mode, cut_bonds) = if settings.fragments.is_empty() {
        let f = groups::fragments(&atoms.z, &atoms.coords, charge, settings.mode)
            .map_err(|e| MoptError::parse(format!("--fragments {}: {e}", settings.mode.word())))?;
        (f.fragment_of, f.mode.word().to_string(), f.cut_bonds)
    } else {
        let f = fragments_of_lists(atoms.z.len(), &settings.fragments)
            .map_err(|e| MoptError::parse(format!("--fragments: {e}")))?;
        let cut = groups::cut_bonds(&atoms.z, &atoms.coords, &f);
        (f, "lists".to_string(), cut)
    };
    Ok(IgmFragments {
        density_cutoff: settings.density_cutoff.value(cut_bonds.len()),
        fragment_of,
        mode,
        cut_bonds,
        hidden: 0,
    })
}

/// The fields of IGM (atoms) or IGMH (`wavefunction`, with `spinors`) with the layers of the
/// grid computed in parallel, the bonding regions above the density cutoff hidden; the
/// fragments.
pub fn igm_grid(
    atoms: &Atoms,
    wavefunction: Option<(&Wavefunction, Option<&Spinors>)>,
    settings: &IgmSettings,
) -> MoptResult<(IgmGrid, IgmFragments)> {
    let mut fragments = igm_fragments(atoms, settings, 0)?;
    let fragment_of = fragments.fragment_of.clone();
    if fragment_of.iter().all(|&f| f == fragment_of[0]) {
        return Err(MoptError::parse(format!(
            "IGM: all atoms are in one fragment ({}): give --fragments, e.g. \"1-3;4-6\" or atoms",
            fragments.mode
        )));
    }
    let x_bohr: Vec<[f64; 3]> = atoms
        .coords
        .iter()
        .map(|p| p.map(|v| v / BOHR_TO_ANGSTROM))
        .collect();
    let calc = |e: mopt_descriptors::DescriptorError| MoptError::calc(e.to_string());
    let basis;
    let density;
    let source = match wavefunction {
        Some((wf, spinors)) => {
            if wf.atomic_numbers != atoms.z {
                return Err(MoptError::parse(
                    "IGMH: the wavefunction is of other atoms than the structure",
                ));
            }
            basis = BasisSet::new(&wf.gaussian_shells()).map_err(calc)?;
            density = wf.density_terms(spinors);
            if density.weights.is_empty() {
                return Err(MoptError::parse(
                    "IGMH: the wavefunction has no occupied orbitals",
                ));
            }
            Some((&basis, &density))
        }
        None => None,
    };
    let mut model =
        Model::with_free_atoms(&atoms.z, &x_bohr, &fragment_of, source, settings.free_atoms)
            .map_err(calc)?;
    // With the cutoff the cut bonds are left out whole: their pairs here, their cores below.
    if fragments.density_cutoff.is_some() {
        model = model.without_pairs(&fragments.cut_bonds).map_err(calc)?;
    }
    let grid = Grid::around(
        &x_bohr,
        settings.margin / BOHR_TO_ANGSTROM,
        settings.spacing / BOHR_TO_ANGSTROM,
        settings.max_points,
    )
    .map_err(calc)?;
    let layers: Vec<Vec<_>> = (0..grid.dims[2])
        .into_par_iter()
        .map(|k| model.layers(&grid, k..k + 1))
        .collect();
    let points: Vec<_> = layers.into_iter().flatten().collect();
    let mut g = assemble(grid, &points).map_err(calc)?;
    if let Some(c) = fragments.density_cutoff {
        fragments.hidden = hide_bonding_regions(&mut g, c);
    }
    Ok((g, fragments))
}

/// `values` as base64 of little-endian 32-bit floats.
pub fn f32_base64(values: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(4 * values.len());
    for v in values {
        bytes.extend_from_slice(&(*v as f32).to_le_bytes());
    }
    super::autots_static::base64_bytes(&bytes)
}

/// The IGM grid as the page reads it (grid in Angstrom), with the free atoms it was made with.
pub fn igm_json(
    kind: &str,
    g: &IgmGrid,
    fragments: &IgmFragments,
    free_atoms: FreeAtoms,
) -> JsonValue {
    let fragment_of = &fragments.fragment_of;
    let mut grid = BTreeMap::new();
    grid.insert(
        "origin".into(),
        numbers(&g.grid.origin.map(|v| v * BOHR_TO_ANGSTROM)),
    );
    grid.insert("spacing".into(), number(g.grid.spacing * BOHR_TO_ANGSTROM));
    grid.insert(
        "dims".into(),
        JsonValue::Array(g.grid.dims.iter().map(|&d| number(d as f64)).collect()),
    );
    let mut m = BTreeMap::new();
    m.insert("kind".into(), JsonValue::String(kind.to_string()));
    m.insert(
        "free_atoms".into(),
        JsonValue::String(free_atoms.word().to_string()),
    );
    m.insert("grid".into(), JsonValue::Object(grid));
    m.insert(
        "fragments".into(),
        JsonValue::Array(fragment_of.iter().map(|&f| number(f as f64)).collect()),
    );
    m.insert(
        "dg_inter".into(),
        JsonValue::String(f32_base64(&g.dg_inter)),
    );
    m.insert(
        "dg_intra".into(),
        JsonValue::String(f32_base64(&g.dg_intra)),
    );
    m.insert(
        "sign_l2_rho".into(),
        JsonValue::String(f32_base64(&g.sign_l2_rho)),
    );
    m.insert(
        "largest_dg_inter".into(),
        number(g.dg_inter.iter().copied().fold(0.0, f64::max)),
    );
    m.insert(
        "fragment_mode".into(),
        JsonValue::String(fragments.mode.clone()),
    );
    m.insert(
        "cut_bonds".into(),
        JsonValue::Array(
            fragments
                .cut_bonds
                .iter()
                .map(|(a, b)| JsonValue::Array(vec![number(*a as f64), number(*b as f64)]))
                .collect(),
        ),
    );
    m.insert(
        "density_cutoff".into(),
        fragments.density_cutoff.map_or(JsonValue::Null, number),
    );
    m.insert("hidden_points".into(), number(fragments.hidden as f64));
    JsonValue::Object(m)
}

/// Charges computed for the page.
#[derive(Debug, Clone, PartialEq)]
pub struct Charges {
    /// What they are.
    pub method: String,
    /// One per atom (e).
    pub values: Vec<f64>,
    /// The orbitals as a Molden file (g-xTB), and the spinors (generalized reference).
    pub molden: Option<(String, Option<String>)>,
}

/// The charges `method` of `sys`: `gxtb` (Mulliken charges of the built-in g-xTB, with its
/// orbitals as a Molden text), `eeqbc` (g-xTB's charge model, no SCF) or `eeq` (EEQ of
/// DFT-D4).
pub fn charges(
    method: &str,
    sys: &MolecularSystem,
    registry: &CalculatorRegistry,
) -> MoptResult<Charges> {
    let options = CalculatorOptions::default();
    match method.trim().to_ascii_lowercase().as_str() {
        "eeq" => Ok(Charges {
            method: "EEQ (DFT-D4)".into(),
            values: crate::pes::dispersion::D4::PBE.charges(sys)?,
            molden: None,
        }),
        "eeqbc" => Ok(Charges {
            method: "EEQ-BC (g-xTB)".into(),
            values: crate::pes::native::gxtb::eeqbc_charges("gxtb", &options, sys)?,
            molden: None,
        }),
        "gxtb" => {
            sys.spin_charge.check_electrons(&sys.elements)?;
            let calc = registry.create("gxtb", &options, sys)?;
            let o = calc.orbitals(sys)?.ok_or_else(|| {
                MoptError::calc("g-xTB gave no orbitals for the charges of moledit")
            })?;
            let populations: Vec<f64> = o
                .mulliken()
                .ok_or_else(|| MoptError::calc("g-xTB: no atoms of the atomic orbitals"))?
                .iter()
                .map(|(n, _)| *n)
                .collect();
            let reference = crate::workflow::descriptors::reference_electrons(&o, sys)
                .map_err(MoptError::calc)?;
            let values = reference
                .iter()
                .zip(&populations)
                .map(|(z, n)| z - n)
                .collect();
            let text = crate::io::molden::molden_text(
                sys,
                Some(&o),
                None,
                &["orbitals of the built-in g-xTB (moledit --charges gxtb)".to_string()],
            )?;
            Ok(Charges {
                method: "Mulliken (g-xTB)".into(),
                values,
                molden: Some((text, crate::io::molden::spinors_json(&o))),
            })
        }
        other => Err(MoptError::parse(format!(
            "--charges: '{other}' is not gxtb, eeqbc or eeq"
        ))),
    }
}
