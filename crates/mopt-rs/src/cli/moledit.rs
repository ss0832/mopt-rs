//! `moledit`: a viewer and editor of molecular structures as one page for the browser, and the
//! same structure edits on the command line.
//!
//! The page holds the structure of a file (or none: one is pasted, dropped, built from SMILES
//! or drawn in it) and the chemistry layer of mopt-rs as WebAssembly (`mopt-chem` with
//! `mopt-descriptors`, `crates/mopt-wasm`, stored base64 in `crates/mopt-rs/assets/`). Nothing
//! leaves the page. In it:
//!
//! - atoms are chosen by clicks (in order, as many as wanted) and moved or turned together; two,
//!   three or four of them give distances, angles and dihedrals; elements,
//!   hydrogens and the one-port groups of mmff-rs 0.2.9 (Copyright (C) 2026 ss0832,
//!   GPL-3.0-or-later; `moledit_fragments.json`) are changed by hand;
//! - atoms and groups of a palette are placed by clicks on empty space, bonded to the chosen
//!   atom or at the depth of the view;
//! - the edits of mopt-chem (replace with fragments of one to four ports, delete with hydrogen
//!   caps, insert, contract, resize, excise, ligand exchange), the 3D build of SMILES and the UFF
//!   clean-up with atoms held run in the page;
//! - trajectories and the frames of Molden files are played (forward, back and forth);
//! - Molden, fchk, wfn and wfx files give normal modes (animated), orbitals and densities as
//!   isosurfaces (every atom its own basis, every frame its own basis and coefficients), the
//!   spinors of a generalized reference (`<stem>_spinors.json`), charges as colours and the
//!   dipole as an arrow, Mayer bond orders and the density matrix by blocks of atoms, and the
//!   Walsh diagram of the frames of a scan (the orbitals followed by their overlaps);
//! - the files of other programs (`mopt_descriptors::files`: Gaussian and ORCA outputs, ORCA
//!   `.hess`, xtb's `g98.out` and `hessian`, VASP `POSCAR`, `CONTCAR`, `OUTCAR`) give their
//!   structures, cells, normal modes, charges, orbital energies and NMR shieldings; cube,
//!   `CHGCAR` and `LOCPOT` files their grids as isosurfaces (no basis needed);
//! - IR and Raman spectra from the intensities of a file and NMR spectra from its shieldings
//!   (sticks broadened, a scale factor, a click on a peak animates its mode or chooses its atoms,
//!   CSV and SVG); mopt-rs computes IR intensities (`-ir`), no Raman activities or shieldings;
//! - descriptors: Crippen logP and counts of mopt-chem, radius of gyration, principal moments,
//!   asphericity, volume, solvent-accessible area, HOMA and puckering of rings;
//! - the interaction regions of IGM and IGMH, from a grid computed by the command
//!   (`--igm`) or in the page.
//!
//! The command writes the page, and also runs the edits without it: `moledit smiles`,
//! `moledit edit OPERATION`, `moledit relax`, `moledit descriptors` (the functions of
//! [`super::moledit_ops`], the code the page runs). The page follows molecule_editor (ss0832),
//! drawn with the viewer of the reports of mopt-rs.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.2).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::autots_report::{escape, STYLE, VIEWER};
use super::moledit_ops::{self as ops, Atoms, EditRequest, IgmSettings};
use crate::core_infra::arg_parser::{parse_atom_list, ParsedArgs};
use crate::core_infra::json::JsonValue;
use crate::domain::{Element, SpinCharge, Units};
use crate::error::{MoptError, MoptResult, ResultExt};
use crate::pes::registry::CalculatorRegistry;

/// The groups of the page: the one-port fragments of mmff-rs.
pub const FRAGMENTS: &str = include_str!("moledit_fragments.json");

/// The chemistry layer as WebAssembly (base64, `tools/wasm/build.sh`).
pub const CHEM_WASM: &str = include_str!("../../assets/mopt_chem.wasm.b64");

/// The script of the page (after the viewer of the reports, whose colours and radii it takes).
const EDIT_SCRIPT: &str = include_str!("moledit_page.js");

/// What `moledit` does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Write the page.
    Page,
    /// Build a structure from SMILES.
    Smiles(String),
    /// Run an edit of mopt-chem.
    Edit(String),
    /// Relax with UFF.
    Relax,
    /// Print the descriptors.
    Descriptors,
}

/// The settings of `moledit`.
#[derive(Debug, Clone, PartialEq)]
pub struct MoleditConfig {
    /// What to do.
    pub action: Action,
    /// The structure (XYZ, extended XYZ, a file of `read_molecular_file`, Molden, fchk, wfn,
    /// wfx, a file of another program of `mopt_descriptors::files`, or `smiles:SMILES`).
    pub input: Option<PathBuf>,
    /// The page or the file to write.
    pub output: Option<PathBuf>,
    /// The seed of the 3D build and of the edits.
    pub seed: u64,
    /// The total charge.
    pub charge: i32,
    /// The spin multiplicity (0: from the parity of the electrons).
    pub multiplicity: u32,
    /// The edit (target, fragment, ...).
    pub edit: EditRequest,
    /// The steps of `relax`.
    pub max_iterations: usize,
    /// Charges for the page: gxtb, eeqbc, eeq (empty: none).
    pub charges: String,
    /// A Molden, fchk, wfn or wfx file for the page.
    pub wavefunction: Option<PathBuf>,
    /// The spinors of a generalized reference (`<stem>_spinors.json`).
    pub spinors: Option<PathBuf>,
    /// The grid of the page: igm, igmh (empty: none).
    pub igm: String,
    /// The fragments of IGM: `auto`, `molecules`, `groups`, `atoms` or `1-3;4-6` (from 1).
    pub fragments: String,
    /// The density cutoff of the bonding regions of IGM (`--igm_density_cutoff`).
    pub igm_density_cutoff: mopt_descriptors::igm::DensityCutoff,
    /// The spacing of the IGM grid (Angstrom).
    pub igm_spacing: f64,
    /// The margin of the IGM grid (Angstrom).
    pub igm_margin: f64,
    /// The free atoms of IGM and of the weights of IGMH (`--igm_atoms`: hf, the default, or
    /// slater).
    pub igm_atoms: mopt_descriptors::igm::FreeAtoms,
    /// The values of `-aerp`, of `-aerpv2` and of `-softbody`: the ellipsoids the page draws.
    pub ellipsoids: [Vec<String>; 3],
}

impl Default for MoleditConfig {
    fn default() -> Self {
        Self {
            action: Action::Page,
            input: None,
            output: None,
            seed: 0,
            charge: 0,
            multiplicity: 0,
            edit: EditRequest {
                caps: true,
                relax: true,
                geometry: "octahedral".into(),
                ..EditRequest::default()
            },
            max_iterations: 2000,
            charges: String::new(),
            wavefunction: None,
            spinors: None,
            igm: String::new(),
            fragments: String::new(),
            igm_density_cutoff: mopt_descriptors::igm::DensityCutoff::Auto,
            igm_spacing: 0.2,
            igm_margin: 2.5,
            igm_atoms: mopt_descriptors::igm::FreeAtoms::Fitted,
            ellipsoids: [Vec::new(), Vec::new(), Vec::new()],
        }
    }
}

/// The words that start an action instead of naming a file.
const ACTIONS: [&str; 5] = ["smiles", "edit", "relax", "descriptors", "page"];

fn opt_path(p: &ParsedArgs, key: &str) -> Option<PathBuf> {
    let v = p.get_str(key, "");
    (!v.is_empty()).then(|| PathBuf::from(v))
}

/// The structure of standard input (`moledit -`, the end of a pipe such as
/// `optmain mol.xyz -print_xyz | moledit -`), saved in `dir` by [`save_piped`]; that file then
/// stands for the input.
pub fn stdin_input(dir: &Path) -> MoptResult<PathBuf> {
    use std::io::{IsTerminal as _, Read as _};
    let stdin = std::io::stdin();
    // Without a pipe the read would wait for the keyboard.
    if stdin.is_terminal() {
        return Err(MoptError::parse(
            "moledit -: standard input is the terminal, not a pipe; give a file, or pipe a \
             structure into it (optmain mol.xyz -print_xyz | moledit -)",
        ));
    }
    let mut bytes = Vec::new();
    stdin.lock().read_to_end(&mut bytes)?;
    save_piped(&piped_text(&bytes), dir)
}

/// The text of the bytes of a pipe: UTF-8 without a byte order mark, UTF-16 with one (Windows
/// PowerShell writes files so, and `Get-Content` or a redirection can hand them on), line ends
/// CR LF made LF; bytes that are not UTF-8 replaced.
pub fn piped_text(bytes: &[u8]) -> String {
    let utf16 = |rest: &[u8], le: bool| {
        let units: Vec<u16> = rest
            .chunks_exact(2)
            .map(|c| {
                if le {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                }
            })
            .collect();
        String::from_utf16_lossy(&units)
    };
    let text = match bytes {
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        [0xFF, 0xFE, rest @ ..] => utf16(rest, true),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, false),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    };
    text.replace("\r\n", "\n")
}

/// The text of a pipe saved as `moledit_stdin.xyz` in `dir` (`moledit_stdin.molden` for a
/// Molden file, as `freqmain -print_molden` gives): the page is then
/// `moledit_stdin_editor.html`, an edit `moledit_stdin_<operation>.xyz`. Several frames (the
/// path of `ircmain` or the chain of `nebmain`) stay frames. Refused with the reason when the
/// text is empty or neither: the log of a command run without `-print_xyz`, for example.
pub fn save_piped(text: &str, dir: &Path) -> MoptResult<PathBuf> {
    if text.trim().is_empty() {
        return Err(MoptError::parse(
            "moledit -: standard input is empty (pipe a structure into it, as in optmain \
             mol.xyz -print_xyz | moledit -)",
        ));
    }
    let molden = text.to_ascii_lowercase().contains("[molden format]");
    let mut saved = text.to_string();
    if !molden {
        let first = text
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
            .trim();
        // An xyz file (`cat mol.xyz | moledit -` or a -print_xyz) starts with the number of
        // atoms. Lines of atoms alone (`El x y z`), which the page reads from a file as well,
        // get the count and an empty comment in front, so that every action reads them.
        let atoms: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if first.parse::<usize>().is_err() {
            if !atoms.iter().all(|l| is_atom_line(l)) {
                return Err(MoptError::parse(format!(
                    "moledit -: standard input is neither an xyz file nor a Molden file (it \
                     starts with '{}'); optmain, ircmain and nebmain write their structures \
                     there with -print_xyz, freqmain its modes with -print_molden, and their \
                     log then goes to standard error",
                    first.chars().take(60).collect::<String>()
                )));
            }
            saved = format!("{}\n\n{}\n", atoms.len(), atoms.join("\n"));
        }
    }
    let path = dir.join(if molden {
        "moledit_stdin.molden"
    } else {
        "moledit_stdin.xyz"
    });
    std::fs::write(&path, saved)?;
    Ok(path)
}

/// Whether `line` is a line of an atom of an xyz file: a symbol, then three numbers.
fn is_atom_line(line: &str) -> bool {
    let f: Vec<&str> = line.split_whitespace().collect();
    f.len() >= 4
        && f[0].chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && f[1..4].iter().all(|x| x.parse::<f64>().is_ok())
}

impl MoleditConfig {
    /// From the parsed command line.
    pub fn from_args(p: &ParsedArgs) -> MoptResult<Self> {
        let mut c = Self::default();
        let pos = p.positionals.as_slice();
        let rest: &[String] = match pos.first().map(String::as_str) {
            Some("smiles") => {
                let text = pos.get(1).ok_or_else(|| {
                    MoptError::parse("moledit smiles SMILES: the SMILES is missing")
                })?;
                c.action = Action::Smiles(text.clone());
                &pos[2..]
            }
            Some("edit") => {
                let op = pos.get(1).ok_or_else(|| {
                    MoptError::parse(
                        "moledit edit OPERATION INPUT: replace, delete, insert, contract, resize, \
                         excise or ligand",
                    )
                })?;
                c.action = Action::Edit(op.to_ascii_lowercase());
                &pos[2..]
            }
            Some("relax") => {
                c.action = Action::Relax;
                &pos[1..]
            }
            Some("descriptors") => {
                c.action = Action::Descriptors;
                &pos[1..]
            }
            Some("page") => &pos[1..],
            _ => pos,
        };
        c.input = match rest {
            [] => None,
            [one] => Some(PathBuf::from(one)),
            _ => {
                return Err(MoptError::parse(format!(
                    "moledit takes one structure file, not {} (the actions are {})",
                    rest.len(),
                    ACTIONS.join(", ")
                )))
            }
        };
        if matches!(
            c.action,
            Action::Edit(_) | Action::Relax | Action::Descriptors
        ) && c.input.is_none()
        {
            return Err(MoptError::parse(
                "moledit: this action needs a structure file (or smiles:SMILES)",
            ));
        }
        c.output = opt_path(p, "output");
        c.seed = u64::try_from(p.get_usize("seed", 0)?).unwrap_or(0);
        c.charge = i32::try_from(p.get_i64("charge", 0)?)
            .map_err(|_| MoptError::parse("--charge is out of range"))?;
        c.multiplicity = u32::try_from(p.get_usize("multiplicity", 0)?)
            .map_err(|_| MoptError::parse("--multiplicity is out of range"))?;
        let atoms = |key: &str| parse_atom_list(&format!("--{key}"), p.get_str(key, ""), None);
        c.edit.operation = match &c.action {
            Action::Edit(op) => op.clone(),
            _ => String::new(),
        };
        c.edit.target = atoms("target")?;
        c.edit.fragment = p.get_str("fragment", "").to_string();
        c.edit.caps = !p.get_bool("no_caps", false);
        c.edit.order = p.get_str("order", "single").to_string();
        c.edit.center = match p.get_str("center", "").trim() {
            "" => None,
            v => Some(
                v.parse::<usize>()
                    .ok()
                    .filter(|&k| k > 0)
                    .ok_or_else(|| MoptError::parse("--center is an atom (from 1)"))?
                    - 1,
            ),
        };
        c.edit.remove = atoms("remove")?;
        c.edit.add = p.get_list("add").to_vec();
        c.edit.geometry = p.get_str("geometry", "octahedral").to_string();
        c.edit.vacant = p.get_usize("vacant", 0)?;
        c.edit.relax = !p.get_bool("no_relax", false);
        c.edit.frozen = atoms("frozen")?;
        c.edit.seed = c.seed;
        c.max_iterations = p.get_usize("max_iterations", 2000)?;
        c.charges = p.get_str("charges", "").trim().to_ascii_lowercase();
        c.wavefunction = opt_path(p, "wavefunction");
        c.spinors = opt_path(p, "spinors");
        c.igm = p.get_str("igm", "").trim().to_ascii_lowercase();
        if !matches!(c.igm.as_str(), "" | "igm" | "igmh") {
            return Err(MoptError::parse("--igm is igm or igmh"));
        }
        c.fragments = p.get_str("fragments", "auto").to_string();
        c.igm_density_cutoff =
            mopt_descriptors::igm::DensityCutoff::parse(p.get_str("igm_density_cutoff", "auto"))
                .map_err(|e| MoptError::parse(format!("--igm_density_cutoff: {e}")))?;
        c.igm_spacing = p.get_f64("igm_spacing", 0.2)?;
        c.igm_margin = p.get_f64("igm_margin", 2.5)?;
        c.igm_atoms = mopt_descriptors::igm::FreeAtoms::parse(p.get_str("igm_atoms", "hf"))
            .map_err(|e| MoptError::parse(format!("--igm_atoms: {e}")))?;
        c.ellipsoids = [
            p.get_list("asymmetric_ellipsoidal_repulsive_potential")
                .to_vec(),
            p.get_list("asymmetric_ellipsoidal_repulsive_potential_v2")
                .to_vec(),
            super::model_ligand::soft_bodies(p)?,
        ];
        let usable = c.igm_spacing > 0.0 && c.igm_margin >= 0.0;
        if !usable {
            return Err(MoptError::parse(
                "--igm_spacing is positive and --igm_margin zero or more",
            ));
        }
        Ok(c)
    }

    fn spin_charge(&self) -> SpinCharge {
        SpinCharge::new(self.charge, self.multiplicity)
    }
}

/// The multiplicity of the input of an edit: `--multiplicity`, else the line `charge
/// multiplicity` of the file (`None`: from the parity of the electrons).
fn given_multiplicity(config: &MoleditConfig, input: &Path) -> Option<i64> {
    if config.multiplicity > 0 {
        return Some(i64::from(config.multiplicity));
    }
    crate::io::xyz::state_of_xyz_file(input)
        .ok()
        .flatten()
        .map(|(_, m)| m)
}

/// The total charge of the input of an edit: `--charge`, else that of the line `charge
/// multiplicity` of the file, else 0.
fn given_charge(config: &MoleditConfig, input: &Path) -> i32 {
    if config.charge != 0 {
        return config.charge;
    }
    crate::io::xyz::state_of_xyz_file(input)
        .ok()
        .flatten()
        .and_then(|(c, _)| i32::try_from(c).ok())
        .unwrap_or(0)
}

fn is_wavefunction_file(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "molden" | "molf" | "fchk" | "fch" | "wfn" | "wfx"
    )
}

/// The text of `path` when it is a file of another program that the page reads itself
/// (`mopt_descriptors::files`: outputs, Hessians, VASP files, grids), by its name or, for an
/// extension that is not one of a structure file, by its content.
fn program_file(path: &Path) -> MoptResult<Option<String>> {
    if is_wavefunction_file(path) || path.to_string_lossy().starts_with("smiles:") {
        return Ok(None);
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let by_name = mopt_descriptors::files::kind_of(&name, "").is_some();
    let structure = matches!(
        ext.as_str(),
        "" | "xyz" | "extxyz" | "trj" | "txt" | "gjf" | "com" | "mol" | "sdf" | "mol2" | "inp"
    );
    if !by_name && structure {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| MoptError::Io(format!("{}: {e}", path.display())))?;
    if by_name || mopt_descriptors::files::kind_of(&name, &text).is_some() {
        Ok(Some(text))
    } else {
        Ok(None)
    }
}

/// The atoms of the file of another program `path` with `text`.
fn program_atoms(path: &Path, text: &str) -> MoptResult<Atoms> {
    let name = path.to_string_lossy();
    let data = mopt_descriptors::files::read_file(&name, text)
        .map_err(|e| MoptError::parse(format!("{}: {e}", path.display())))?;
    let (z, coords, _) = mopt_descriptors::files::atoms_of(&data)
        .map_err(|e| MoptError::parse(format!("{}: {e}", path.display())))?;
    Ok(Atoms {
        z,
        coords,
        comment: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
    })
}

/// The text the page starts from: an XYZ file as it is (every frame, its cell), any other
/// structure file converted to XYZ; nothing for a Molden or fchk file (the page reads it).
fn structure_text(path: &Path) -> MoptResult<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if matches!(ext.as_str(), "xyz" | "extxyz" | "trj" | "txt" | "") {
        // Read once to tell a bad file here rather than in the page.
        crate::io::xyz::read_xyz_trajectory_file(path, SpinCharge::default(), None)
            .context(path.display())?;
        return Ok(std::fs::read_to_string(path)?);
    }
    let system = crate::io::chem_formats::read_molecular_file(path, SpinCharge::default(), None)
        .context(path.display())?;
    Ok(crate::io::xyz::format_xyz_system(&system, None))
}

/// The structure of `path` (`smiles:SMILES` builds one; a Molden or fchk file gives its first
/// frame); with a graph when built from SMILES.
fn read_atoms(
    path: &Path,
    sc: SpinCharge,
    seed: u64,
) -> MoptResult<(Atoms, Option<mopt_chem::edit::Structure>)> {
    let text = path.to_string_lossy();
    if let Some(smiles) = text.strip_prefix("smiles:") {
        let (s, energy) = ops::smiles_structure(smiles, seed)?;
        let comment = format!("{} (UFF {energy:.4} kcal/mol)", smiles.trim());
        return Ok((ops::atoms_of(&s, comment), Some(s)));
    }
    if let Some(text) = program_file(path)? {
        return Ok((program_atoms(path, &text)?, None));
    }
    if is_wavefunction_file(path) {
        let w = ops::read_wavefunction(path, None)?;
        let f = w
            .frames
            .first()
            .ok_or_else(|| MoptError::parse("the wavefunction file has no structure"))?;
        return Ok((
            Atoms {
                z: f.atomic_numbers.clone(),
                coords: f
                    .coords_bohr
                    .iter()
                    .map(|p| p.map(|v| v * mopt_descriptors::elements::BOHR_TO_ANGSTROM))
                    .collect(),
                comment: w.name.clone(),
            },
            None,
        ));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let sys = if matches!(ext.as_str(), "xyz" | "extxyz" | "trj" | "txt" | "") {
        crate::io::xyz::read_xyz_file(path, sc, None)
    } else {
        crate::io::chem_formats::read_molecular_file(path, sc, None)
    }
    .context(path.display())?;
    Ok((Atoms::of_system(&sys), None))
}

/// The data of a page.
#[derive(Debug, Clone, Default)]
pub struct PageData {
    /// The structure as XYZ (every frame), or empty.
    pub text: String,
    /// Its name.
    pub name: String,
    /// A Molden, fchk, wfn or wfx file: name, text, spinors.
    pub wavefunction: Option<(String, String, Option<String>)>,
    /// A file of another program the page reads (`mopt_descriptors::files`): name, text.
    pub file: Option<(String, String)>,
    /// Charges: method, values.
    pub charges: Option<(String, Vec<f64>)>,
    /// The IGM grid (as [`ops::igm_json`] writes it).
    pub igm: Option<JsonValue>,
    /// Ellipsoids to draw, as the options `-aerp`, `-aerpv2` and `-softbody` give them (empty: none).
    pub ellipsoids: String,
    /// Notes shown when the page opens.
    pub notes: Vec<String>,
}

/// The page with `text` (XYZ; empty: none) under the name `name`.
pub fn page(text: &str, name: &str) -> String {
    page_with(&PageData {
        text: text.to_string(),
        name: name.to_string(),
        ..PageData::default()
    })
}

/// The parameters of `-aerp` (GNB) and `-aerpv2` (UFF) for H to Rn, by which the page turns the
/// ellipsoids: well depth (Hartree) and van der Waals distance (Bohr) of each element.
fn lennard_jones_parameters() -> JsonValue {
    use crate::parameters::forcefield as ff;
    let table = |depth: fn(Element) -> f64, distance: fn(Element) -> f64| {
        let rows = (1..=86u8).filter_map(|z| Element::from_atomic_number(z).ok());
        JsonValue::Array(
            rows.map(|el| {
                JsonValue::Array(vec![
                    JsonValue::Number(depth(el)),
                    JsonValue::Number(distance(el)),
                ])
            })
            .collect(),
        )
    };
    let mut out = BTreeMap::new();
    out.insert(
        "gnb".to_string(),
        table(ff::gnb_vdw_well_depth_hartree, ff::gnb_vdw_distance_bohr),
    );
    out.insert(
        "uff".to_string(),
        table(ff::uff_vdw_well_depth_hartree, ff::uff_vdw_distance_bohr),
    );
    // What the page needs of the soft bodies: the radius of the sphere of their volume and the decay
    // length of the repulsion (Angstrom), the scale of the damping, and C6 of the free atoms.
    use crate::pes::bias::soft_body as soft;
    let number = |v: f64| JsonValue::Number(v);
    let c6 = (1..=86u8)
        .filter_map(|z| Element::from_atomic_number(z).ok())
        .map(|el| number(crate::pes::dispersion::d3::free_atom_c6(el)))
        .collect();
    out.insert(
        "soft".to_string(),
        JsonValue::Object(BTreeMap::from([
            (
                "radius".to_string(),
                number(soft::RADIUS * Units::BOHR_TO_ANGSTROM),
            ),
            (
                "decay".to_string(),
                number(soft::DECAY * Units::BOHR_TO_ANGSTROM),
            ),
            ("damping".to_string(), number(soft::DAMPING)),
            ("c6".to_string(), JsonValue::Array(c6)),
        ])),
    );
    JsonValue::Object(out)
}

/// The page of `data`.
pub fn page_with(data: &PageData) -> String {
    let mut start = BTreeMap::new();
    start.insert("text".to_string(), JsonValue::String(data.text.clone()));
    start.insert("name".to_string(), JsonValue::String(data.name.clone()));
    if let Some((name, text, spinors)) = &data.wavefunction {
        let mut w = BTreeMap::new();
        w.insert("name".to_string(), JsonValue::String(name.clone()));
        w.insert("text".to_string(), JsonValue::String(text.clone()));
        w.insert(
            "spinors".to_string(),
            spinors.clone().map_or(JsonValue::Null, JsonValue::String),
        );
        start.insert("wavefunction".to_string(), JsonValue::Object(w));
    }
    if let Some((name, text)) = &data.file {
        let mut f = BTreeMap::new();
        f.insert("name".to_string(), JsonValue::String(name.clone()));
        f.insert("text".to_string(), JsonValue::String(text.clone()));
        start.insert("file".to_string(), JsonValue::Object(f));
    }
    if let Some((method, values)) = &data.charges {
        let mut q = BTreeMap::new();
        q.insert("method".to_string(), JsonValue::String(method.clone()));
        q.insert(
            "values".to_string(),
            JsonValue::Array(values.iter().map(|v| JsonValue::Number(*v)).collect()),
        );
        start.insert("charges".to_string(), JsonValue::Object(q));
    }
    if let Some(igm) = &data.igm {
        start.insert("igm".to_string(), igm.clone());
    }
    if !data.ellipsoids.is_empty() {
        start.insert(
            "ellipsoids".to_string(),
            JsonValue::String(data.ellipsoids.clone()),
        );
    }
    start.insert("lj".to_string(), lennard_jones_parameters());
    start.insert(
        "notes".to_string(),
        JsonValue::Array(
            data.notes
                .iter()
                .map(|n| JsonValue::String(n.clone()))
                .collect(),
        ),
    );
    let start = JsonValue::Object(start)
        .to_string_compact()
        .replace('<', super::autots_report::JSON_LESS_THAN);
    let title = if data.name.is_empty() {
        "Molecule editor".to_string()
    } else {
        format!("Molecule editor · {}", escape(&data.name))
    };
    format!(
        r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{STYLE}{EDIT_STYLE}</style>
</head>
<body>
<header class="topbar glass"><div class="topbar-inner">
<div class="brand">{title}</div>
<nav aria-label="Sections"><a href="#editor">Editor</a><a href="#drop">Structure</a><a href="#credits">Credits</a></nav>
<div class="seg" role="group" aria-label="Theme"><button type="button" data-theme-choice="auto">Auto</button><button type="button" data-theme-choice="light">Light</button><button type="button" data-theme-choice="dark">Dark</button></div>
</div></header>
<main>
<section class="card glass" id="editor"><h2>{title}</h2>
<div class="toolbar"><label>Tool <select id="tool" aria-label="Tool"><option value="choose">Choose atoms</option><option value="draw">Draw (place atoms)</option></select></label><button type="button" id="undo" title="Ctrl+Z">Undo</button><button type="button" id="redo" title="Ctrl+Y">Redo</button><button type="button" id="delete" title="Delete">Delete chosen</button><button type="button" id="deselect" title="Esc">Choose none</button><button type="button" id="fit">Fit</button><button type="button" id="fill-all">Fill every atom with H</button><label>Labels <select id="labels" aria-label="Labels"><option value="element-index">Element and number</option><option value="element">Element</option><option value="index">Number</option><option value="charge">Charge</option><option value="none">None</option></select></label><label>Style <select id="style" aria-label="Style"><option value="ball">Ball and stick</option><option value="stick">Sticks</option><option value="spacefill">Space-filling</option></select></label><label>Colours <select id="colour-by" aria-label="Colours"><option value="element">Element</option><option value="charge">Charge</option></select></label><label><input type="checkbox" id="show-dipole" checked> Dipole</label><label>Background <input type="color" id="bg-colour" value="#ffffff" aria-label="Background colour of the figure"></label><button type="button" id="bg-theme" title="The background of the theme (light or dark)">Theme background</button><button type="button" id="save">Save XYZ</button><button type="button" id="copy">Copy XYZ</button></div>
<div class="toolbar palette" id="palette" aria-label="Palette"><span class="note">Place:</span><button type="button" data-place="C" class="on">C</button><button type="button" data-place="H">H</button><button type="button" data-place="N">N</button><button type="button" data-place="O">O</button><button type="button" data-place="F">F</button><button type="button" data-place="P">P</button><button type="button" data-place="S">S</button><button type="button" data-place="Cl">Cl</button><button type="button" data-place="Br">Br</button><button type="button" data-place="I">I</button><button type="button" data-place="B">B</button><button type="button" data-place="Si">Si</button><span class="note">groups:</span><button type="button" data-place="group:me">Me</button><button type="button" data-place="group:et">Et</button><button type="button" data-place="group:ph">Ph</button><button type="button" data-place="group:oh">OH</button><button type="button" data-place="group:nh2">NH2</button><button type="button" data-place="group:cn">CN</button><button type="button" data-place="group:no2">NO2</button><button type="button" data-place="group:cooh">COOH</button><button type="button" data-place="group:cf3">CF3</button><button type="button" data-place="group:tbu">tBu</button><input id="palette-other" list="palette-list" placeholder="other element or group" size="18" aria-label="Another element or group"><label><input type="checkbox" id="place-h"> fill new atoms with H</label></div>
<div class="workspace"><div class="viewbox"><canvas id="canvas" aria-label="The structure: drag to turn, Shift+drag to move, wheel to zoom, click atoms to choose them, click empty space to place atoms when drawing"></canvas><p class="note" id="summary"></p></div>
<aside class="side"><div id="panel"></div><p id="status" class="note"></p>
<details open id="build"><summary>Build and clean up (mopt-chem)</summary>
<div class="row"><input id="smiles" placeholder="SMILES, e.g. CC(=O)Oc1ccccc1C(=O)O" size="24" aria-label="SMILES"><input id="smiles-seed" type="number" value="0" min="0" step="1" aria-label="Seed" title="seed"><button type="button" id="smiles-build">Build 3D</button></div>
<div class="row"><button type="button" id="uff-relax">UFF clean-up</button><button type="button" id="uff-energy">UFF energy</button><button type="button" id="hold" title="Atoms held in UFF clean-ups and edits">Hold chosen</button><button type="button" id="release">Hold none</button><label>Charge <input id="chem-charge" type="number" value="0" step="1" aria-label="Total charge"></label></div>
<p class="note" id="chem-out"></p></details>
<details id="chem"><summary>Edits (mopt-chem)</summary>
<p class="note">On the chosen atoms. Replace, contract and resize take a fragment: a name of mopt-chem (methyl, phenyl, methylene, amide, phenylene, ...) or a SMILES with ports [*:1], [*:2]. Insert puts a two-port linker into the bond of the two chosen atoms. Ligand: the metal first, then a donor atom of each ligand to remove.</p>
<div class="row"><input id="chem-fragment" list="chem-fragments" placeholder="fragment" size="18" aria-label="Fragment"><label><input type="checkbox" id="chem-relax" checked> UFF after</label></div>
<p class="note" id="chem-preset-info">Presets: click one to take it; typing in the field narrows them. The SMILES shows on hover.</p>
<div class="presets" id="chem-presets" aria-label="The fragments of mopt-chem">{presets}</div>
<div class="row"><button type="button" data-chem="replace">Replace</button><button type="button" data-chem="delete">Delete</button><label><input type="checkbox" id="chem-caps" checked> H caps</label><button type="button" data-chem="insert">Insert</button><button type="button" data-chem="contract">Contract</button><button type="button" data-chem="resize">Resize</button></div>
<div class="row"><button type="button" data-chem="excise">Excise</button><select id="chem-order" aria-label="Bond order of the excision"><option value="single">single</option><option value="double">double</option><option value="triple">triple</option></select></div>
<div class="row"><button type="button" data-chem="ligand">Ligand</button><input id="chem-add" placeholder="add: [*:1]->N, ..." size="16" aria-label="Ligands to add"><select id="chem-geometry" aria-label="Coordination geometry"><option value="octahedral">octahedral</option><option value="square-planar">square planar</option><option value="tetrahedral">tetrahedral</option><option value="trigonal-bipyramidal">trigonal bipyramidal</option><option value="trigonal-planar">trigonal planar</option><option value="linear">linear</option></select><label>vacant <input id="chem-vacant" type="number" value="0" min="0" step="1" aria-label="Vacant sites"></label></div></details>
<details id="playback"><summary>Playback</summary>
<div class="row"><button type="button" id="prev">◀</button><button type="button" id="play">Play</button><button type="button" id="next">▶</button><label>fps <input id="speed" type="range" min="1" max="30" value="8" aria-label="Frames per second"></label><label><input type="checkbox" id="bounce"> back and forth</label></div>
<div class="row"><input id="frame-slider" type="range" min="0" max="0" value="0" aria-label="Frame"><span class="note" id="play-info"></span></div></details>
<details id="wave"><summary>Orbitals, modes, charges</summary>
<p class="note" id="wf-info"></p>
<div class="row"><select id="orbitals" aria-label="Orbitals"></select><select id="spinor-part" hidden aria-label="Part of a spinor"><option value="abs2">|ψ|²</option><option value="abs2_alpha">|ψα|²</option><option value="abs2_beta">|ψβ|²</option><option value="re_alpha">Re ψα</option><option value="im_alpha">Im ψα</option><option value="re_beta">Re ψβ</option><option value="im_beta">Im ψβ</option></select></div>
<div class="row"><label>iso <input id="orbital-iso" type="number" value="0.05" step="0.005" min="0" aria-label="Isovalue"></label><label>grid <input id="orbital-spacing" type="number" value="0.25" step="0.05" min="0.05" aria-label="Grid spacing (Bohr)" title="Bohr"></label><button type="button" id="orbital-show">Orbital</button><button type="button" id="density-show">Density</button><button type="button" id="surface-clear">Clear</button></div>
<div class="row"><select id="modes" aria-label="Normal modes"></select><label>amplitude <input id="mode-amplitude" type="number" value="0.3" step="0.05" min="0" aria-label="Amplitude (Angstrom)"></label><button type="button" id="mode-play">Animate</button></div>
<div class="row"><button type="button" id="walsh-show" title="The orbital energies of every frame, followed by their overlaps">Walsh diagram</button></div><canvas id="walsh" hidden aria-label="Walsh diagram"></canvas>
<p class="note" id="charges-info"></p><canvas id="heatmap" hidden aria-label="The density matrix by blocks of atoms"></canvas></details>
<details id="grids"><summary>Grids (cube, CHGCAR, LOCPOT)</summary>
<p class="note" id="grid-info">Drop or choose a cube, CHGCAR or LOCPOT file in “Structure”.</p>
<div class="row"><select id="grid-set" aria-label="Set of values"></select><label>iso <input id="grid-iso" type="number" value="0.05" step="0.005" aria-label="Isovalue"></label><label><input type="checkbox" id="grid-signed" checked> ± both signs</label><button type="button" id="grid-show">Show</button><button type="button" id="grid-clear">Clear</button></div></details>
<details id="spectra"><summary>Spectra (IR, Raman, NMR)</summary>
<p class="note" id="spectrum-info">From the numbers of a file (Gaussian or ORCA output, ORCA .hess, xtb g98.out, Molden with [INT], as optmain and freqmain write it with -ir); mopt-rs computes no Raman activities or shieldings.</p>
<div class="row"><select id="spectrum-kind" aria-label="Spectrum"><option value="ir">IR</option><option value="raman">Raman</option><option value="nmr">NMR</option></select><select id="spectrum-shape" aria-label="Line shape"><option value="lorentzian">Lorentzian</option><option value="gaussian">Gaussian</option></select><label>width <input id="spectrum-width" type="number" value="10" step="1" min="0" aria-label="Full width at half maximum" title="cm⁻¹ (IR, Raman) or ppm (NMR)"></label><label>scale <input id="spectrum-scale" type="number" value="1.0" step="0.001" min="0" aria-label="Frequency scale factor"></label></div>
<div class="row" id="nmr-row"><select id="nmr-element" aria-label="Nucleus"></select><label>reference σ <input id="nmr-reference" type="number" step="0.01" size="8" aria-label="Shielding of the reference (ppm)" title="ppm"></label><label>reference file <input type="file" id="nmr-reference-file" aria-label="The output of the reference compound"></label></div>
<div class="row"><button type="button" id="spectrum-draw">Draw</button><button type="button" id="spectrum-csv">CSV</button><button type="button" id="spectrum-svg">SVG</button></div>
<canvas id="spectrum" width="360" height="220" hidden aria-label="Spectrum: click a peak to animate its mode or to choose its atoms"></canvas></details>
<details id="ovoids"><summary>Ellipsoids (-aerp, -aerpv2, -softbody)</summary>
<p class="note">The asymmetric ellipsoids of the repulsive potentials, as the options take them: well (kJ/mol), six semi-axes x+,x-,y+,y-,z+,z- (Å), distance from the root (Å), root and axis atom, off-target atoms (0: none). z runs from the root to the axis atom; each ellipsoid is turned about it to where the potential is lowest, as in a calculation. The soft bodies of model ligands (-softbody, ten values each) are ellipsoids on their bonds; a flat one is drawn with its face where the energy is lowest, while a calculation takes the mean over its turn.</p>
<textarea id="ovoid-text" rows="3" aria-label="Ellipsoids" placeholder="-aerp 1.0 1.8,1.8,1.8,1.8,2.0,2.0 2.5 1,2 0"></textarea>
<div class="row"><button type="button" id="ovoid-show">Show</button><button type="button" id="ovoid-clear">Clear</button><button type="button" id="ovoid-add" title="A line for the chosen atoms: A the root, B the axis atom">Add for A, B</button></div>
<div class="row"><label>surface <select id="ovoid-surface"><option value="axes">the semi-axes</option></select></label><label>opacity <input id="ovoid-alpha" type="range" min="0.1" max="1" step="0.05" value="0.45" aria-label="Opacity"></label></div>
<div id="ovoid-out"></div></details>
<details id="desc"><summary>Descriptors</summary><div class="row"><button type="button" id="desc-run">Compute</button></div><div id="desc-out"></div></details>
<details id="igm"><summary>Interaction regions (IGM, IGMH)</summary>
<p class="note" id="igm-info"></p>
<div class="row"><select id="igm-which" aria-label="Which"><option value="inter">δg inter</option><option value="intra">δg intra</option></select><label>iso <input id="igm-iso" type="number" value="0.01" step="0.001" min="0" aria-label="Isovalue (a.u.)"></label><button type="button" id="igm-show">Show</button></div>
<div class="row"><select id="igm-mode" aria-label="Fragments" title="auto: the molecules, or the rigid groups of one molecule"><option value="auto">auto</option><option value="molecules">molecules</option><option value="groups">rigid groups</option><option value="atoms">heavy atoms</option><option value="custom">lists:</option></select><input id="igm-fragments" placeholder="lists: 1-3; 4-6" size="14" aria-label="Fragments as lists"><label>ρ cutoff <input id="igm-cutoff" value="auto" size="5" aria-label="Density cutoff of the bonding regions (a.u.)" title="auto (0.1 a.u. when covalent bonds are cut), off, or a number: δg is hidden where ρ is above it and λ2 &lt; 0, and the two atoms of every cut bond are left out of δginter; λ2 &gt; 0 is never hidden"></label><select id="igm-kind" aria-label="Model"><option value="auto">IGMH if a wavefunction</option><option value="IGM">IGM</option><option value="IGMH">IGMH</option></select><select id="igm-atoms" aria-label="Free atoms" title="The free atoms of IGM and of the Hirshfeld weights of IGMH"><option value="hf">HF free atoms</option><option value="slater">Slater free atoms</option></select><label>grid <input id="igm-spacing" type="number" value="0.2" step="0.05" min="0.05" aria-label="Grid spacing (Angstrom)" title="Angstrom"></label><button type="button" id="igm-recompute">New grid here</button></div></details>
</aside></div>
<p class="note">Drag to turn, Shift+drag (or the right button) to move, the wheel to zoom; a click chooses an atom or lets it go (A, B, C, D in the order of the clicks), as many as wanted; the chosen atoms move as one piece with Alt+drag and turn with Alt+Shift+drag. With the tool “Draw”, a click on empty space places the element or group of the palette, bonded to the chosen atom (else at the depth of the view), and chooses it. Two atoms set a distance or replace the side of B, three an angle, four a dihedral; a fragment is every atom on that side of the bond, and in a ring the atom alone moves. Delete, Ctrl+Z, Ctrl+Y and Esc work on the figure. Bonds are drawn from the covalent radii (1.2 times their sum), without the images of a cell.</p>
</section>
<section class="card glass" id="drop"><h2>Structure</h2><p class="note">Paste XYZ (extended XYZ keeps its cell, every frame of a trajectory can be chosen), or choose files or drop them here: Molden, fchk, wfn, wfx (a Molden file with its <code>_spinors.json</code>); Gaussian or ORCA output, ORCA <code>.hess</code>, xtb <code>g98.out</code> or <code>hessian</code> (after its structure); cube, VASP <code>POSCAR</code>, <code>CONTCAR</code>, <code>OUTCAR</code>, <code>CHGCAR</code>, <code>LOCPOT</code>. Nothing leaves this page.</p>
<textarea id="text" rows="6" spellcheck="false" aria-label="The structure as XYZ"></textarea>
<div class="toolbar"><input type="file" id="file" multiple aria-label="A structure file"><button type="button" id="load">Load the text</button><select id="frame" hidden aria-label="Frame"></select></div></section>
<section class="card glass" id="credits"><h2>Rights and credits</h2><p>This page was generated by mopt-rs {version} (<code>moledit</code>), Copyright © 2023–2026 ss0832, free software under the GNU General Public License, version 3 or later (GPL-3.0-or-later), with no warranty. It holds the chemistry layer of mopt-rs (mopt-chem and mopt-descriptors) as WebAssembly, GPL-3.0-or-later. The groups of “Replace” and of the palette are the built-in one-port fragments of mmff-rs 0.2.9, Copyright © 2026 ss0832, GPL-3.0-or-later, as its replace operation puts them in place of a hydrogen of methane; the edits of mopt-chem are ported from mmff-rs. The page follows molecule_editor (ss0832). The structures you edit are yours; mopt-rs claims no rights to them.</p></section>
</main>
<datalist id="elements"></datalist><datalist id="fragments-list"></datalist><datalist id="chem-fragments"></datalist><datalist id="palette-list">{palette}</datalist>
<script type="application/json" id="fragments">{fragments}</script>
<script type="application/json" id="start">{start}</script>
<script type="application/octet-stream" id="chem-wasm">{wasm}</script>
<script type="application/json" id="models">{{}}</script>
<script type="application/json" id="page-info">{{"layers":null}}</script>
{VIEWER}
<script>
{EDIT_SCRIPT}
</script>
</body>
</html>
"##,
        version = crate::VERSION,
        fragments = FRAGMENTS
            .trim()
            .replace('<', super::autots_report::JSON_LESS_THAN),
        wasm = CHEM_WASM.trim(),
        palette = palette_options(),
        presets = fragment_presets(),
    )
}

/// The built-in fragments of mopt-chem as buttons, by their number of ports: substituents
/// (one), linkers (two), and the hubs of three and four; each with its SMILES as the title.
fn fragment_presets() -> String {
    const GROUPS: [(usize, &str); 4] = [
        (1, "One port: substituents (Replace)"),
        (2, "Two ports: linkers (Insert, Contract, Resize)"),
        (3, "Three ports"),
        (4, "Four ports"),
    ];
    let ported: Vec<(&str, &str, usize)> = mopt_chem::fragments::NAMES
        .iter()
        .filter_map(|&n| {
            mopt_chem::fragments::builtin_smiles(n).map(|s| (n, s, s.matches("[*:").count()))
        })
        .collect();
    let mut out = String::new();
    for (ports, title) in GROUPS {
        let names: Vec<&(&str, &str, usize)> =
            ported.iter().filter(|(_, _, p)| *p == ports).collect();
        if names.is_empty() {
            continue;
        }
        out.push_str(&format!(
            "<h4>{} ({})</h4><div class=\"chips\">",
            title,
            names.len()
        ));
        for (n, s, _) in names {
            out.push_str(&format!(
                "<button type=\"button\" data-frag=\"{0}\" title=\"{1}\">{0}</button>",
                escape(n),
                escape(s)
            ));
        }
        out.push_str("</div>");
    }
    out
}

/// The elements and the names of the groups for the field "other element or group".
fn palette_options() -> String {
    let mut out = String::new();
    for z in 1..=86u8 {
        if let Some(s) = mopt_chem::element::symbol(z) {
            out.push_str(&format!("<option value=\"{s}\">"));
        }
    }
    if let Ok(doc) = JsonValue::parse(FRAGMENTS) {
        if let Some(list) = doc.get("fragments").and_then(JsonValue::as_array) {
            for g in list {
                if let Some(n) = g.get("name").and_then(JsonValue::as_str) {
                    out.push_str(&format!("<option value=\"{}\">", escape(n)));
                }
            }
        }
    }
    out
}

/// What a run of `moledit` wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct MoleditOutcome {
    /// The files written.
    pub written: Vec<PathBuf>,
    /// What to tell the user.
    pub message: String,
}

fn stem_of(path: &Path) -> String {
    let t = path.to_string_lossy();
    if let Some(s) = t.strip_prefix("smiles:") {
        let clean: String = s
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .take(30)
            .collect();
        return if clean.is_empty() {
            "smiles".into()
        } else {
            clean
        };
    }
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "molecule".to_string())
}

fn beside(path: &Path, name: String) -> PathBuf {
    if path.to_string_lossy().starts_with("smiles:") {
        PathBuf::from(name)
    } else {
        path.with_file_name(name)
    }
}

fn is_html(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("html") || e.eq_ignore_ascii_case("htm"))
}

/// Write `atoms` to `output`: XYZ, or a page with them (`.html`).
fn write_atoms(atoms: &Atoms, output: &Path, name: &str) -> MoptResult<()> {
    if is_html(output) {
        std::fs::write(output, page(&atoms.xyz(), name))?;
    } else {
        std::fs::write(output, atoms.xyz())?;
    }
    Ok(())
}

/// Run `moledit` with the calculators of `registry` (g-xTB for `--charges gxtb`).
pub fn run_with(
    config: &MoleditConfig,
    registry: &CalculatorRegistry,
) -> MoptResult<MoleditOutcome> {
    let sc = config.spin_charge();
    match &config.action {
        Action::Smiles(text) => {
            let (atoms, energy) = ops::from_smiles(text, config.seed)?;
            let out = config
                .output
                .clone()
                .unwrap_or_else(|| PathBuf::from("smiles.xyz"));
            write_atoms(&atoms, &out, "smiles")?;
            Ok(MoleditOutcome {
                message: format!(
                    "moledit smiles: {} atoms, UFF {energy:.4} kcal/mol: {}",
                    atoms.z.len(),
                    out.display()
                ),
                written: vec![out],
            })
        }
        Action::Edit(op) => {
            let input = config.input.as_deref().unwrap_or(Path::new(""));
            let (atoms, graph) = read_atoms(input, sc, config.seed)?;
            let s = match graph {
                Some(s) => s,
                None => ops::structure(&atoms, given_charge(config, input))?,
            };
            let r = ops::run_edit(&s, &config.edit)?;
            let z: Vec<u8> = r.structure.molecule.atoms.iter().map(|a| a.z).collect();
            let edited = ops::atoms_of(
                &r.structure,
                ops::state_comment(
                    &z,
                    i64::from(r.structure.molecule.total_charge()),
                    given_multiplicity(config, input),
                    format!(
                        "{} (moledit edit {op}{})",
                        atoms.comment.trim(),
                        r.energy
                            .map_or(String::new(), |e| format!(", UFF {e:.4} kcal/mol"))
                    ),
                ),
            );
            let out = config
                .output
                .clone()
                .unwrap_or_else(|| beside(input, format!("{}_{op}.xyz", stem_of(input))));
            write_atoms(&edited, &out, &stem_of(input))?;
            Ok(MoleditOutcome {
                message: format!(
                    "moledit edit {op}: {} -> {} atoms (added {}){}: {}",
                    atoms.z.len(),
                    edited.z.len(),
                    r.added.len(),
                    r.energy
                        .map_or(String::new(), |e| format!(", UFF {e:.4} kcal/mol")),
                    out.display()
                ),
                written: vec![out],
            })
        }
        Action::Relax => {
            let input = config.input.as_deref().unwrap_or(Path::new(""));
            let (atoms, graph) = read_atoms(input, sc, config.seed)?;
            let s = match graph {
                Some(s) => s,
                None => ops::structure(&atoms, given_charge(config, input))?,
            };
            let r = ops::relax(&s, &config.edit.frozen, config.max_iterations)?;
            let relaxed = Atoms {
                z: atoms.z.clone(),
                coords: r.coords.clone(),
                comment: ops::state_comment(
                    &atoms.z,
                    i64::from(s.molecule.total_charge()),
                    given_multiplicity(config, input),
                    format!(
                        "{} (moledit relax, UFF {:.4} kcal/mol)",
                        atoms.comment.trim(),
                        r.energy
                    ),
                ),
            };
            let out = config
                .output
                .clone()
                .unwrap_or_else(|| beside(input, format!("{}_uff.xyz", stem_of(input))));
            write_atoms(&relaxed, &out, &stem_of(input))?;
            Ok(MoleditOutcome {
                message: format!(
                    "moledit relax: UFF {:.4} kcal/mol after {} steps ({}): {}",
                    r.energy,
                    r.iterations,
                    if r.converged {
                        "converged"
                    } else {
                        "not converged"
                    },
                    out.display()
                ),
                written: vec![out],
            })
        }
        Action::Descriptors => {
            let input = config.input.as_deref().unwrap_or(Path::new(""));
            let (atoms, _) = read_atoms(input, sc, config.seed)?;
            let d = ops::descriptors(&atoms, config.charge)?;
            let out = config
                .output
                .clone()
                .unwrap_or_else(|| beside(input, format!("{}_descriptors.json", stem_of(input))));
            std::fs::write(&out, d.to_string_pretty())?;
            Ok(MoleditOutcome {
                message: format!(
                    "{}\nmoledit descriptors: {}",
                    descriptor_lines(&d),
                    out.display()
                ),
                written: vec![out],
            })
        }
        Action::Page => run_page(config, registry),
    }
}

/// The descriptors as lines of text.
pub fn descriptor_lines(d: &JsonValue) -> String {
    let mut lines = Vec::new();
    if let Some(m) = d.as_object() {
        for (k, v) in m {
            let text = match v {
                JsonValue::Number(x) => format!("{x:.6}"),
                JsonValue::String(s) => s.clone(),
                other => other.to_string_compact(),
            };
            lines.push(format!("{k:<22} {text}"));
        }
    }
    lines.join("\n")
}

fn run_page(config: &MoleditConfig, registry: &CalculatorRegistry) -> MoptResult<MoleditOutcome> {
    let sc = config.spin_charge();
    let mut data = PageData::default();
    let mut written = Vec::new();
    // The wavefunction: given, or the input itself.
    let wave_path = config.wavefunction.clone().or_else(|| {
        config
            .input
            .as_ref()
            .filter(|p| is_wavefunction_file(p))
            .cloned()
    });
    let mut wave = match &wave_path {
        Some(p) => Some(ops::read_wavefunction(p, config.spinors.as_deref())?),
        None => None,
    };
    let program = match &config.input {
        Some(path) => program_file(path)?,
        None => None,
    };
    let atoms: Option<Atoms> = match (&config.input, program) {
        (Some(path), Some(text)) => {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            data.name.clone_from(&name);
            // A file without atoms (xtb's hessian) still goes to the page.
            let atoms = program_atoms(path, &text).ok();
            data.file = Some((name, text));
            atoms
        }
        (Some(path), None) if is_wavefunction_file(path) => {
            data.name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            Some(read_atoms(path, sc, config.seed)?.0)
        }
        (Some(path), None) => {
            data.text = structure_text(path)?;
            data.name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            Some(read_atoms(path, sc, config.seed)?.0)
        }
        (None, _) => None,
    };
    for (flag, values) in ["-aerp", "-aerpv2", "-softbody"]
        .iter()
        .zip(&config.ellipsoids)
    {
        if values.is_empty() {
            continue;
        }
        let a = atoms
            .as_ref()
            .ok_or_else(|| MoptError::parse(format!("{flag} needs a structure")))?;
        if *flag == "-softbody" {
            super::bias::check_soft_bodies(flag, values, a.z.len())?;
        } else {
            super::bias::ellipsoids_of_option(flag, values, a.z.len())?;
        }
        if !data.ellipsoids.is_empty() {
            data.ellipsoids.push('\n');
        }
        data.ellipsoids.push_str(flag);
        for v in values {
            data.ellipsoids.push(' ');
            data.ellipsoids
                .push_str(if v.trim().is_empty() { "0" } else { v.trim() });
        }
    }
    if !config.charges.is_empty() {
        let a = atoms
            .as_ref()
            .ok_or_else(|| MoptError::parse("--charges needs a structure"))?;
        let c = ops::charges(&config.charges, &a.system(sc)?, registry)?;
        data.notes.push(format!(
            "Charges: {} of the first structure ({:.3} e in all).",
            c.method,
            c.values.iter().sum::<f64>()
        ));
        data.charges = Some((c.method.clone(), c.values.clone()));
        if wave.is_none() {
            if let Some((molden, spinors)) = &c.molden {
                let frames = mopt_descriptors::wavefunction::read(molden)
                    .map_err(|e| MoptError::calc(format!("the Molden text of g-xTB: {e}")))?;
                wave = Some(ops::WavefunctionFile {
                    name: "g-xTB orbitals".into(),
                    text: molden.clone(),
                    frames,
                    spinors_text: spinors.clone(),
                });
            }
        }
    }
    if !config.igm.is_empty() {
        let a = atoms
            .as_ref()
            .ok_or_else(|| MoptError::parse("--igm needs a structure"))?;
        let mode = mopt_chem::groups::FragmentMode::parse(&config.fragments);
        let lists: Vec<Vec<usize>> = if mode.is_some() {
            Vec::new()
        } else {
            config
                .fragments
                .split([';', '|'])
                .filter(|s| !s.trim().is_empty())
                .map(|s| parse_atom_list("--fragments", s, Some(a.z.len())))
                .collect::<MoptResult<_>>()?
        };
        let settings = IgmSettings {
            fragments: lists,
            mode: mode.unwrap_or(mopt_chem::groups::FragmentMode::Auto),
            density_cutoff: config.igm_density_cutoff,
            spacing: config.igm_spacing,
            margin: config.igm_margin,
            max_points: 1_500_000,
            free_atoms: config.igm_atoms,
        };
        let (kind, source) = if config.igm == "igmh" {
            let w = wave.as_ref().ok_or_else(|| {
                MoptError::parse(
                    "--igm igmh needs a wavefunction: a Molden or fchk input, --wavefunction, or \
                     --charges gxtb",
                )
            })?;
            let f = w
                .frames
                .first()
                .ok_or_else(|| MoptError::parse("the wavefunction file has no structure"))?;
            let spinors = match &w.spinors_text {
                Some(t) => Some(ops::spinors_of(t, f)?),
                None => None,
            };
            ("IGMH", Some((f.clone(), spinors)))
        } else {
            ("IGM", None)
        };
        let (grid, fragments) =
            ops::igm_grid(a, source.as_ref().map(|(f, s)| (f, s.as_ref())), &settings)?;
        data.notes.push(format!(
            "{kind} grid of {} points computed by the command: {}.",
            grid.grid.len(),
            fragments.note()
        ));
        data.igm = Some(ops::igm_json(kind, &grid, &fragments, config.igm_atoms));
    }
    if let Some(w) = wave {
        data.wavefunction = Some((w.name, w.text, w.spinors_text));
    }
    let output = config
        .output
        .clone()
        .unwrap_or_else(|| match &config.input {
            Some(path) => path.with_file_name(format!("{}_editor.html", stem_of(path))),
            None => PathBuf::from("moledit.html"),
        });
    std::fs::write(&output, page_with(&data))?;
    written.push(output.clone());
    Ok(MoleditOutcome {
        message: format!(
            "moledit: {} (open it in a browser; nothing is sent from it)",
            output.display()
        ),
        written,
    })
}

/// Write the page of `config` (without calculators); returns its path.
pub fn run(config: &MoleditConfig) -> MoptResult<PathBuf> {
    let registry = CalculatorRegistry::native();
    let out = run_with(config, &registry)?;
    out.written
        .into_iter()
        .next()
        .ok_or_else(|| MoptError::calc("moledit wrote nothing"))
}

/// The style of the page beside that of the reports.
const EDIT_STYLE: &str = r#"
main { max-width: 1500px; margin: 0 auto; padding: 0 16px 40px; }
.toolbar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 6px 0 10px; }
.toolbar button, .side button { font: inherit; font-size: .86rem; padding: 4px 10px; border-radius: 9px; border: 1px solid var(--line); background: var(--glass-strong); color: var(--fg); cursor: pointer; }
.toolbar button:hover, .side button:hover { border-color: var(--accent); }
.toolbar button.on { border-color: var(--accent); background: var(--accent-soft); }
.palette button { min-width: 2.4em; }
.toolbar select, .side select, .side input, .toolbar input, #text { font: inherit; font-size: .86rem; padding: 3px 8px; border-radius: 9px; border: 1px solid var(--line); background: var(--glass-strong); color: var(--fg); }
.toolbar label { font-size: .86rem; color: var(--muted); }
.toolbar input[type="color"] { width: 2.4em; height: 1.9em; padding: 1px 2px; vertical-align: middle; cursor: pointer; }
.workspace { display: grid; grid-template-columns: minmax(0, 1fr) 380px; gap: 14px; }
@media (max-width: 900px) { .workspace { grid-template-columns: minmax(0, 1fr); } }
.viewbox canvas { display: block; width: 100%; height: 66vh; min-height: 380px; border-radius: 12px; border: 1px solid var(--line); cursor: grab; touch-action: none; background: var(--viewer-bg); }
.side h3 { font-size: .98rem; margin: 12px 0 6px; }
.side details { border-top: 1px solid var(--line); padding: 6px 0; }
.side summary { cursor: pointer; font-weight: 600; font-size: .92rem; }
.side .row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 4px 0; }
.side input[type="number"] { width: 5.5em; }
.side input[type="range"] { flex: 1 1 120px; }
.side select { max-width: 100%; }
.side .chosen { margin: 0 0 6px; }
.side label { font-size: .84rem; color: var(--muted); }
.presets { max-height: 15em; overflow-y: auto; border: 1px solid var(--line); border-radius: 9px; padding: 4px 6px; margin: 4px 0; }
.presets h4 { font-size: .8rem; font-weight: 600; color: var(--muted); margin: 6px 0 3px; }
.presets .chips { display: flex; flex-wrap: wrap; gap: 4px; }
.side .presets button { font-size: .78rem; padding: 2px 7px; border-radius: 7px; }
.side .presets button.on { border-color: var(--accent); background: var(--accent-soft); }
table.desc { font-size: .8rem; border-collapse: collapse; width: 100%; }
table.desc th { text-align: left; font-weight: 600; padding: 2px 6px 2px 0; vertical-align: top; }
table.desc td { padding: 2px 0; }
#heatmap { margin-top: 6px; border: 1px solid var(--line); border-radius: 6px; image-rendering: pixelated; }
#walsh { margin-top: 6px; border: 1px solid var(--line); border-radius: 6px; max-width: 100%; }
#spectrum { margin-top: 6px; border: 1px solid var(--line); border-radius: 6px; width: 100%; cursor: crosshair; background: #fff; }
#text, #ovoid-text { width: 100%; box-sizing: border-box; font-family: ui-monospace, Consolas, monospace; font-size: .8rem; }
#drop.over { outline: 2px dashed var(--accent); }
p.warn { color: var(--bad); }
"#;

#[cfg(test)]
#[path = "moledit_tests.rs"]
mod tests;
