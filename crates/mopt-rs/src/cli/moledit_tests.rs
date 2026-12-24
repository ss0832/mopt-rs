//! Tests of `moledit`: the page (the structure, the groups, the WebAssembly module, the charges,
//! the wavefunction and the IGM grid in it), a file of another format as XYZ, the command line
//! (SMILES, every edit, relax, descriptors, compared with mopt-chem called directly), the grids
//! of IGM and IGMH, and the bases of every atom read back from a Molden file.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.2.2).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;
use crate::cli::spec::MOLEDIT;
use mopt_chem::edit as chem_edit;
use mopt_chem::fragments::Fragment;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mopt_moledit_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn config(args: &[&str]) -> MoptResult<MoleditConfig> {
    let p = super::super::option::parser("moledit", MOLEDIT).parse(args)?;
    MoleditConfig::from_args(&p)
}

const WATER_DIMER: &str = "6\nwater dimer\nO -1.551 0.000 -0.114\nH -1.934 0.000 0.762\nH -0.599 0.000 0.040\nO 1.351 0.000 0.085\nH 1.680 -0.762 -0.373\nH 1.680 0.762 -0.373\n";

#[test]
fn the_ellipsoids_of_a_command_go_to_the_page() {
    let dir = scratch("ovoids");
    let file = dir.join("dimer.xyz");
    std::fs::write(&file, WATER_DIMER).unwrap();
    let f = file.display().to_string();
    let axes = "1.8,1.2,1.7,1.3,2.0,1.4";
    let page = |atoms: &str, axes: &str| {
        let c = config(&[&f, "-aerp", "1.0", axes, "2.5", atoms, "0"]).unwrap();
        run_with(&c, &CalculatorRegistry::native())
    };
    let out = page("1,2", axes).unwrap();
    let text = std::fs::read_to_string(&out.written[0]).unwrap();
    assert!(text.contains(&format!("-aerp 1.0 {axes} 2.5 1,2 0")));
    // The parameters by which the page turns them, for H to Rn.
    let lj = lennard_jones_parameters();
    for set in ["gnb", "uff"] {
        assert_eq!(lj.get(set).and_then(JsonValue::as_array).unwrap().len(), 86);
    }
    // Soft bodies with the ratio of their axes, and the radius of the sphere of their volume.
    let soft = |atoms: &str, ratio: &str| {
        let body = ["1.0", "2.0", "0", "0", "2.5", ratio, "1.6", atoms, "0", "0"];
        let mut args = vec![f.as_str(), "-softbody"];
        args.extend(body);
        run_with(&config(&args).unwrap(), &CalculatorRegistry::native())
    };
    let text = std::fs::read_to_string(&soft("1,2", "1.4").unwrap().written[0]).unwrap();
    assert!(text.contains("-softbody 1.0 2.0 0 0 2.5 1.4 1.6 1,2 0 0"));
    let own = lj.get("soft").unwrap();
    let radius = own.get("radius").and_then(JsonValue::as_f64).unwrap();
    assert_eq!(
        own.get("c6").and_then(JsonValue::as_array).unwrap().len(),
        86
    );
    assert!((radius - 2.0).abs() < 1e-12);
    assert!(soft("1,9", "1.4").is_err());
    assert!(soft("1,2", "-1").is_err());
    // What a calculation would refuse is refused here.
    assert!(page("1,9", axes).is_err());
    assert!(page("1,1", axes).is_err());
    assert!(page("1,2", "1.8,1.2").is_err());
    assert!(page("1,2", "1.8,1.2,1.7,-1.3,2.0,1.4").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_groups_of_mmff_rs_are_whole() {
    let doc = JsonValue::parse(FRAGMENTS).unwrap();
    let groups = doc.get("fragments").and_then(JsonValue::as_array).unwrap();
    assert_eq!(groups.len(), 127);
    for g in groups {
        let name = g.get("name").and_then(JsonValue::as_str).unwrap();
        let atoms = g.get("atoms").and_then(JsonValue::as_array).unwrap();
        assert!(!atoms.is_empty(), "{name}");
        // The attaching atom first, at the origin; the port a unit vector.
        let first = atoms[0].as_array().unwrap();
        for coordinate in first.iter().skip(1).take(3) {
            assert!(coordinate.as_f64().unwrap().abs() < 1e-9, "{name}");
        }
        let port: Vec<f64> = g
            .get("port")
            .and_then(JsonValue::as_array)
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let length = port.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((length - 1.0).abs() < 1e-3, "{name}: {length}");
    }
    let names: Vec<&str> = groups
        .iter()
        .filter_map(|g| g.get("name").and_then(JsonValue::as_str))
        .collect();
    for wanted in [
        "methyl",
        "phenyl",
        "tert-butyl",
        "trifluoromethyl",
        "2-pyridyl",
        "1-adamantyl",
    ] {
        assert!(names.contains(&wanted), "{wanted}");
    }
    // The short names of the palette are aliases of groups.
    for alias in [
        "me", "et", "ph", "oh", "nh2", "cn", "no2", "cooh", "cf3", "tbu",
    ] {
        assert!(
            groups.iter().any(|g| g
                .get("alias")
                .and_then(JsonValue::as_array)
                .is_some_and(|a| a.iter().any(|v| v.as_str() == Some(alias)))),
            "{alias}"
        );
    }
}

#[test]
fn the_page_holds_the_structure_the_editor_and_the_module() {
    let dir = scratch("page");
    let xyz = "3\nwater </script> Lattice=\"5 0 0 0 5 0 0 0 5\" pbc=\"T T T\"\nO 0 0 0\nH 0.76 0.59 0\nH -0.76 0.59 0\n";
    let input = dir.join("water.xyz");
    std::fs::write(&input, xyz).unwrap();
    let config = MoleditConfig {
        input: Some(input),
        ..MoleditConfig::default()
    };
    let out = run(&config).unwrap();
    assert_eq!(out, dir.join("water_editor.html"));
    let html = std::fs::read_to_string(&out).unwrap();
    for part in [
        "<title>Molecule editor · water.xyz</title>",
        "id=\"canvas\"",
        "data-do=\"distance\"",
        "data-do=\"replace\"",
        "function setDihedral(a, b, c, d, value, mode)",
        "function replace(root, target, f)",
        "function fillHydrogens(i)",
        // An edited structure has no energy of the one before in its comment.
        "function editedComment(comment)",
        "mol.comment = editedComment(mol.comment || '');",
        "window.moptViewer",
        "mmff-rs 0.2.9",
        // Placing, playback, the edits of mopt-chem, SMILES, UFF, orbitals, IGM.
        "function placeAt(sx, sy)",
        "function stepFrame()",
        "function chemEdit(operation, extra)",
        "function buildSmiles(text, seed)",
        "function relaxUff()",
        "function showOrbital(field, iso, spacing)",
        "function igmSurface(which, iso)",
        "data-chem=\"ligand\"",
        "window.moptEditor = {",
        "demo: demo",
    ] {
        assert!(html.contains(part), "{part}");
    }
    // The module of the chemistry layer is in the page (base64 of "\0asm").
    let wasm_start = html.find("id=\"chem-wasm\">").unwrap() + "id=\"chem-wasm\">".len();
    assert!(html[wasm_start..].starts_with("AGFzbQ"));
    assert!(html.len() > CHEM_WASM.len());
    // The text of the file is in the page as it is, and cannot end its script.
    assert!(html.contains("water \\u003c/script> Lattice=\\\"5 0 0 0 5 0 0 0 5\\\""));
    assert_eq!(
        html.matches("</script>").count(),
        html.matches("<script").count()
    );
    // The presets of "Edits (mopt-chem)": every built-in fragment of mopt-chem as a button
    // with its SMILES, grouped by its ports.
    assert_eq!(
        html.matches(" data-frag=\"").count(),
        mopt_chem::fragments::NAMES.len()
    );
    assert!(html.contains("data-frag=\"methyl\" title=\"[*:1]C\">methyl</button>"));
    assert!(html.contains("data-frag=\"methylene\" title=\"[*:1]C[*:2]\">methylene</button>"));
    for group in ["One port: substituents", "Two ports: linkers"] {
        assert!(html.contains(&format!("<h4>{group}")), "{group}");
    }
    assert!(html.contains("function showPresets()"));
    // The background of the figure: any colour, or that of the theme.
    assert!(html.contains("<input type=\"color\" id=\"bg-colour\""));
    assert!(html.contains("id=\"bg-theme\"") && html.contains("function setBackground(hex)"));
    // Without a file: an empty page, under the name moledit.html.
    let empty = page("", "");
    assert!(empty.contains("<title>Molecule editor</title>") && empty.contains("\"text\":\"\""));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_file_of_another_format_comes_as_xyz() {
    let dir = scratch("mol");
    let mol = "methane\n  test\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n    0.6300    0.6300    0.6300 H   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0  0  0  0\nM  END\n";
    let input = dir.join("m.mol");
    std::fs::write(&input, mol).unwrap();
    let text = structure_text(&input).unwrap();
    assert!(
        text.starts_with("2\n") && text.contains("C ") && text.contains("H "),
        "{text}"
    );
    // A file that is no structure is refused before the page is written.
    let bad = dir.join("bad.xyz");
    std::fs::write(&bad, "two\nnot a structure\n").unwrap();
    let config = MoleditConfig {
        input: Some(bad),
        output: Some(dir.join("x.html")),
        ..MoleditConfig::default()
    };
    assert!(run(&config).is_err());
    assert!(!dir.join("x.html").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The files of other programs (an output in the layout of Gaussian, a POSCAR by its name): their
/// atoms are the structure of the command, their text goes to the page, which reads it itself.
/// The output is synthetic (hand-written in the layout Gaussian prints).
#[test]
fn the_files_of_other_programs_go_to_the_page() {
    let dir = scratch("programs");
    let log = [
        " Entering Gaussian System, Link 0=g16",
        " Charge =  0 Multiplicity = 1",
        "                         Standard orientation:",
        " ---------------------------------------------------------------------",
        " Center     Atomic      Atomic             Coordinates (Angstroms)",
        " Number     Number       Type             X           Y           Z",
        " ---------------------------------------------------------------------",
        "      1          8           0        0.000000    0.000000    0.117300",
        "      2          1           0        0.000000    0.757200   -0.469200",
        "      3          1           0        0.000000   -0.757200   -0.469200",
        " ---------------------------------------------------------------------",
        " SCF Done:  E(RHF) =  -76.0107465151     A.U. after   10 cycles",
        " Normal termination of Gaussian",
        "",
    ]
    .join("\n");
    let input = dir.join("water.log");
    std::fs::write(&input, &log).unwrap();
    let (atoms, graph) = read_atoms(&input, SpinCharge::default(), 0).unwrap();
    assert_eq!(atoms.z, vec![8, 1, 1]);
    assert!(graph.is_none() && (atoms.coords[1][1] - 0.7572).abs() < 1e-9);
    let out = run_with(
        &config(&[input.to_str().unwrap()]).unwrap(),
        &CalculatorRegistry::native(),
    )
    .unwrap();
    let html = std::fs::read_to_string(&out.written[0]).unwrap();
    assert!(
        html.contains("\"file\":{\"name\":\"water.log\""),
        "the file in the page"
    );
    assert!(html.contains("Standard orientation:") && html.contains("id=\"spectra\""));
    let poscar = dir.join("POSCAR");
    std::fs::write(
        &poscar,
        "water in a box\n1.0\n8.0 0.0 0.0\n0.0 8.0 0.0\n0.0 0.0 8.0\nO H\n1 2\nCartesian\n4.0 4.0 4.1173\n4.0 4.7572 3.5308\n4.0 3.2428 3.5308\n",
    )
    .unwrap();
    let (cell, _) = read_atoms(&poscar, SpinCharge::default(), 0).unwrap();
    assert_eq!(cell.z, vec![8, 1, 1]);
    assert!((cell.coords[1][1] - 4.7572).abs() < 1e-9);
    // A structure file is still read as a structure.
    assert!(program_file(&dir.join("absent.xyz")).unwrap().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_command_line_names_the_actions() {
    let c = config(&["smiles", "CCO", "-o", "e.xyz", "--seed", "3"]).unwrap();
    assert_eq!(c.action, Action::Smiles("CCO".into()));
    assert_eq!(
        (c.seed, c.output.clone()),
        (3, Some(PathBuf::from("e.xyz")))
    );
    let c = config(&[
        "edit",
        "replace",
        "in.xyz",
        "--target",
        "5,7-8",
        "--fragment",
        "methyl",
        "--frozen",
        "1",
        "--no_relax",
    ])
    .unwrap();
    assert_eq!(c.action, Action::Edit("replace".into()));
    assert_eq!(c.input, Some(PathBuf::from("in.xyz")));
    assert_eq!(c.edit.target, vec![4, 6, 7]);
    assert_eq!(c.edit.frozen, vec![0]);
    assert!(!c.edit.relax && c.edit.caps);
    let c = config(&[
        "edit",
        "ligand",
        "pt.xyz",
        "--center",
        "2",
        "--remove",
        "4",
        "--geometry",
        "square-planar",
        "--add",
        "[*:1]->N",
        "[*:1]->N",
    ])
    .unwrap();
    assert_eq!(c.edit.center, Some(1));
    assert_eq!(c.edit.add.len(), 2);
    let c = config(&["mol.xyz", "--igm", "igm", "--fragments", "1-3;4-6"]).unwrap();
    assert_eq!((c.action.clone(), c.igm.as_str()), (Action::Page, "igm"));
    // The free atoms: the fitted ones by default, those of Slater's rules on request.
    assert_eq!(c.igm_atoms, mopt_descriptors::igm::FreeAtoms::Fitted);
    let c = config(&["mol.xyz", "--igm", "igm", "--igm_atoms", "slater"]).unwrap();
    assert_eq!(c.igm_atoms, mopt_descriptors::igm::FreeAtoms::Slater);
    assert!(config(&["mol.xyz", "--igm", "igm", "--igm_atoms", "sto"]).is_err());
    assert!(config(&["edit", "replace"]).is_err());
    assert!(config(&["relax"]).is_err());
    assert!(config(&["a.xyz", "b.xyz"]).is_err());
    assert!(config(&["a.xyz", "--igm", "nci"]).is_err());
}

/// A charged or open-shell structure written by `moledit` keeps its state in the line `charge
/// multiplicity` that every command reads (2.4.1: the pyridinium cation of a SMILES was written
/// with the SMILES in that line and read as neutral); a neutral singlet keeps its comment.
#[test]
fn a_charged_or_open_shell_structure_keeps_its_state_in_the_file() {
    let (cation, _) = ops::from_smiles("c1cc[nH+]cc1", 0).unwrap();
    assert_eq!(cation.comment, "1 1");
    assert_eq!(
        crate::io::xyz::state_of_xyz(&cation.xyz()),
        Some((1, 1)),
        "{}",
        cation.xyz()
    );
    let (anion, _) = ops::from_smiles("C[O-]", 0).unwrap();
    assert_eq!(anion.comment, "-1 1");
    let (neutral, _) = ops::from_smiles("CCO", 0).unwrap();
    assert!(neutral.comment.starts_with("CCO (moledit smiles"));
    // Water: a triplet is kept, a doublet does not fit its ten electrons (a singlet then).
    assert_eq!(
        ops::state_comment(&[8, 1, 1], 0, Some(3), "w".to_string()),
        "0 3"
    );
    assert_eq!(
        ops::state_comment(&[8, 1, 1], 0, Some(2), "w".to_string()),
        "w"
    );
    assert_eq!(
        ops::state_comment(&[6, 1, 1, 1], 0, None, "m".to_string()),
        "0 2"
    );
}

/// The structure of SMILES and every edit of the command equal those of mopt-chem called
/// directly (the code the page runs as WebAssembly), coordinates included.
#[test]
fn smiles_and_edits_are_those_of_mopt_chem() {
    let (atoms, energy) = ops::from_smiles("CCO", 0).unwrap();
    let direct = mopt_chem::build::embed_with(
        &mopt_chem::smiles::parse("CCO").unwrap(),
        &mopt_chem::build::EmbedOptions::default(),
    )
    .unwrap();
    assert_eq!(atoms.coords, direct.coords);
    assert_eq!(energy, direct.energy);
    assert_eq!(atoms.z.len(), 9);
    let opts = chem_edit::EditOptions::default();
    let frag = |n: &str| Fragment::named_or_smiles(n).unwrap();
    let request = |op: &str| EditRequest {
        operation: op.into(),
        caps: true,
        relax: true,
        order: "single".into(),
        geometry: "square-planar".into(),
        ..EditRequest::default()
    };
    let same = |a: &chem_edit::EditResult, b: &chem_edit::EditResult| {
        assert_eq!(a.structure.coords, b.structure.coords);
        assert_eq!(
            a.structure.molecule.formula(),
            b.structure.molecule.formula()
        );
    };
    // Replace a hydrogen of ethanol by a methyl.
    let (s, _) = ops::smiles_structure("CCO", 0).unwrap();
    let h = (0..s.molecule.atoms.len())
        .rev()
        .find(|&i| s.molecule.atoms[i].z == 1)
        .unwrap();
    let mut r = request("replace");
    r.target = vec![h];
    r.fragment = "methyl".into();
    let a = ops::run_edit(&s, &r).unwrap();
    same(
        &a,
        &chem_edit::replace(&s, &[h], &frag("methyl"), &opts).unwrap(),
    );
    assert_eq!(a.structure.molecule.formula(), "C3H8O");
    // Delete the O with a hydrogen cap.
    let mut r = request("delete");
    r.target = vec![2];
    let a = ops::run_edit(&s, &r).unwrap();
    same(&a, &chem_edit::delete(&s, &[2], true, &opts).unwrap());
    assert_eq!(a.structure.molecule.formula(), "C2H6");
    // Butane: insert a methylene, contract, resize, excise.
    let (b, _) = ops::smiles_structure("CCCC", 0).unwrap();
    let mut r = request("insert");
    r.target = vec![1, 2];
    let a = ops::run_edit(&b, &r).unwrap();
    same(
        &a,
        &chem_edit::insert(&b, 1, 2, &frag("methylene"), &opts).unwrap(),
    );
    assert_eq!(a.structure.molecule.formula(), "C5H12");
    let mut r = request("contract");
    r.target = vec![1, 2];
    r.fragment = "methylene".into();
    let a = ops::run_edit(&b, &r).unwrap();
    same(
        &a,
        &chem_edit::contract(&b, &[1, 2], Some(&frag("methylene")), &opts).unwrap(),
    );
    assert_eq!(a.structure.molecule.formula(), "C3H8");
    let mut r = request("resize");
    r.target = vec![1];
    r.fragment = "[*:1]CC[*:2]".into();
    let a = ops::run_edit(&b, &r).unwrap();
    same(
        &a,
        &chem_edit::resize(&b, &[1], &frag("[*:1]CC[*:2]"), &opts).unwrap(),
    );
    assert_eq!(a.structure.molecule.formula(), "C5H12");
    let mut r = request("excise");
    r.target = vec![1];
    let a = ops::run_edit(&b, &r).unwrap();
    same(
        &a,
        &chem_edit::excise(&b, &[1], mopt_chem::BondOrder::Single, &opts).unwrap(),
    );
    assert_eq!(a.structure.molecule.formula(), "C3H8");
    // Ethylenediamine on Pt by two ammines.
    let (p, _) = ops::smiles_structure("Cl[Pt]1(Cl)<-NCCN->1", 0).unwrap();
    let pt = (0..p.molecule.atoms.len())
        .find(|&i| p.molecule.atoms[i].z == 78)
        .unwrap();
    let n = (0..p.molecule.atoms.len())
        .find(|&i| p.molecule.atoms[i].z == 7)
        .unwrap();
    let mut r = request("ligand");
    r.center = Some(pt);
    r.remove = vec![n];
    r.add = vec!["[*:1]->N".into(), "[*:1]->N".into()];
    let a = ops::run_edit(&p, &r).unwrap();
    let ammine = frag("[*:1]->N");
    same(
        &a,
        &chem_edit::ligand(
            &p,
            pt,
            &[n],
            &[ammine.clone(), ammine],
            &chem_edit::CoordinationGeometry::SquarePlanar,
            0,
            &opts,
        )
        .unwrap(),
    );
    assert_eq!(a.structure.molecule.formula(), "Cl2H6N2Pt");
    // Unknown operations and missing arguments are refused.
    assert!(ops::run_edit(&s, &request("rotate")).is_err());
    assert!(ops::run_edit(&s, &request("replace")).is_err());
}

/// The command writes the structures: SMILES to XYZ, an edit of an XYZ file (the graph
/// perceived from the geometry, as the page does), UFF, descriptors.
#[test]
fn the_command_writes_smiles_edits_relaxed_structures_and_descriptors() {
    let dir = scratch("cli");
    let registry = CalculatorRegistry::native();
    let xyz = dir.join("ethanol.xyz");
    let out = run_with(
        &config(&["smiles", "CCO", "-o", xyz.to_str().unwrap()]).unwrap(),
        &registry,
    )
    .unwrap();
    assert_eq!(out.written, vec![xyz.clone()]);
    let text = std::fs::read_to_string(&xyz).unwrap();
    assert!(text.starts_with("9\nCCO (moledit smiles"), "{text}");
    // Delete the O of the file (atom 3) with a cap: the graph perceived from the coordinates.
    let out = run_with(
        &config(&["edit", "delete", xyz.to_str().unwrap(), "--target", "3"]).unwrap(),
        &registry,
    )
    .unwrap();
    let edited = dir.join("ethanol_delete.xyz");
    assert_eq!(out.written, vec![edited.clone()]);
    assert!(std::fs::read_to_string(&edited).unwrap().starts_with("8\n"));
    let (atoms, _) = read_atoms(&xyz, SpinCharge::default(), 0).unwrap();
    let s = ops::structure(&atoms, 0).unwrap();
    let direct = chem_edit::delete(&s, &[2], true, &chem_edit::EditOptions::default()).unwrap();
    let (back, _) = read_atoms(&edited, SpinCharge::default(), 0).unwrap();
    for (p, q) in back.coords.iter().zip(&direct.structure.coords) {
        for k in 0..3 {
            assert!((p[k] - q[k]).abs() < 1e-9);
        }
    }
    // A page with the edited structure for an output ending in .html.
    let html = dir.join("insert.html");
    run_with(
        &config(&[
            "edit",
            "insert",
            "smiles:CCCC",
            "--target",
            "2,3",
            "-o",
            html.to_str().unwrap(),
        ])
        .unwrap(),
        &registry,
    )
    .unwrap();
    assert!(std::fs::read_to_string(&html)
        .unwrap()
        .contains("\"text\":\"17\\n"));
    // UFF: a stretched structure comes back down, the held atom stays.
    let mut stretched = atoms.clone();
    // (A small stretch: the bond graph perceived from it is that of the structure.)
    stretched.coords[0][0] += 0.15;
    let st = dir.join("stretched.xyz");
    std::fs::write(&st, stretched.xyz()).unwrap();
    let before = mopt_chem::uff::energy(&s.molecule, &stretched.coords).unwrap();
    let out = run_with(
        &config(&["relax", st.to_str().unwrap(), "--frozen", "1"]).unwrap(),
        &registry,
    )
    .unwrap();
    let (relaxed, _) = read_atoms(&out.written[0], SpinCharge::default(), 0).unwrap();
    let after = mopt_chem::uff::energy(&s.molecule, &relaxed.coords).unwrap();
    assert!(after < before - 1.0, "{before} {after}");
    assert!((relaxed.coords[0][0] - stretched.coords[0][0]).abs() < 1e-9);
    // Descriptors of benzene: those of mopt-chem, a flat ring with HOMA near 1.
    let out = run_with(
        &config(&["descriptors", "smiles:c1ccccc1"]).unwrap(),
        &registry,
    )
    .unwrap();
    let json = std::fs::read_to_string(&out.written[0]).unwrap();
    let d = JsonValue::parse(&json).unwrap();
    let _ = std::fs::remove_file(&out.written[0]);
    let (bz, _) = ops::smiles_structure("c1ccccc1", 0).unwrap();
    let perceived = mopt_chem::perceive::from_geometry(
        &bz.molecule.atoms.iter().map(|a| a.z).collect::<Vec<u8>>(),
        &bz.coords,
        0,
    )
    .unwrap();
    let logp = mopt_chem::descriptors::crippen_logp(&perceived);
    assert!((d.get("logp").unwrap().as_f64().unwrap() - logp).abs() < 1e-12);
    let ring = &d.get("rings").unwrap().as_array().unwrap()[0];
    assert!(ring.get("homa").unwrap().as_f64().unwrap() > 0.9);
    assert!(ring.get("planarity").unwrap().as_f64().unwrap() < 0.01);
    assert!((d.get("anisotropy").unwrap().as_f64().unwrap() - 0.25).abs() < 0.01);
    assert!(out.message.contains("radius_of_gyration"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The grid of IGM computed in parallel equals that of one thread; the page holds it; the
/// fragments default to the molecules.
#[test]
fn igm_grids_of_a_water_dimer() {
    let dir = scratch("igm");
    let input = dir.join("dimer.xyz");
    std::fs::write(&input, WATER_DIMER).unwrap();
    let (atoms, _) = read_atoms(&input, SpinCharge::default(), 0).unwrap();
    assert_eq!(ops::molecules(&atoms), vec![0, 0, 0, 1, 1, 1]);
    let settings = IgmSettings {
        fragments: Vec::new(),
        mode: mopt_chem::groups::FragmentMode::Auto,
        density_cutoff: mopt_descriptors::igm::DensityCutoff::Auto,
        spacing: 0.25,
        margin: 2.0,
        max_points: 200_000,
        free_atoms: mopt_descriptors::igm::FreeAtoms::Fitted,
    };
    let (g, info) = ops::igm_grid(&atoms, None, &settings).unwrap();
    // Two molecules with auto: the molecules, nothing cut, no cutoff (the fields as before).
    assert_eq!(info.mode, "molecules");
    assert!(info.cut_bonds.is_empty() && info.density_cutoff.is_none() && info.hidden == 0);
    let frags = info.fragment_of.clone();
    let x: Vec<[f64; 3]> = atoms
        .coords
        .iter()
        .map(|p| p.map(|v| v / mopt_descriptors::elements::BOHR_TO_ANGSTROM))
        .collect();
    let serial = mopt_descriptors::igm::Model::new(&atoms.z, &x, &frags, None)
        .unwrap()
        .grid(&g.grid)
        .unwrap();
    assert_eq!(g, serial);
    assert!(g.dg_inter.iter().all(|v| *v >= 0.0));
    let largest = g.dg_inter.iter().copied().fold(0.0, f64::max);
    assert!(largest > 0.01);
    // The free atoms of Slater's rules: their own grid (the same points), coarser atoms whose
    // tails fall off sooner (a lower largest dg_inter), and the page told which atoms it has.
    let slater_settings = IgmSettings {
        free_atoms: mopt_descriptors::igm::FreeAtoms::Slater,
        ..settings.clone()
    };
    let (s, _) = ops::igm_grid(&atoms, None, &slater_settings).unwrap();
    assert_eq!(s.grid, g.grid);
    let slater_largest = s.dg_inter.iter().copied().fold(0.0, f64::max);
    assert!(
        slater_largest > 0.0 && slater_largest < largest,
        "{slater_largest} {largest}"
    );
    let page = ops::igm_json("IGM", &s, &info, mopt_descriptors::igm::FreeAtoms::Slater);
    assert_eq!(
        page.get("free_atoms").and_then(JsonValue::as_str),
        Some("slater")
    );
    // One molecule of one rigid group (water) needs fragments.
    let one = Atoms {
        z: atoms.z[..3].to_vec(),
        coords: atoms.coords[..3].to_vec(),
        comment: String::new(),
    };
    assert!(ops::igm_grid(&one, None, &settings).is_err());
    // The page with the grid.
    let out = run_with(
        &config(&[
            input.to_str().unwrap(),
            "--igm",
            "igm",
            "--fragments",
            "1-3;4-6",
            "--igm_spacing",
            "0.3",
        ])
        .unwrap(),
        &CalculatorRegistry::native(),
    )
    .unwrap();
    let html = std::fs::read_to_string(&out.written[0]).unwrap();
    assert!(html.contains("\"kind\":\"IGM\"") && html.contains("\"dg_inter\":\""));
    assert!(html.contains("\"fragments\":[0,0,0,1,1,1]"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Charges of the command in the page: EEQ, EEQ-BC and g-xTB (with its orbitals as a Molden
/// text, which the page reads; IGMH from them). The Molden text of g-xTB keeps every atom its
/// own contractions: the hydrogens of the dimer, of other charges, have other q-vSZP shells,
/// and the reader of the page gives the coefficients of the reader of mopt-rs.
#[test]
fn charges_orbitals_and_igmh_in_the_page() {
    let dir = scratch("charges");
    let input = dir.join("dimer.xyz");
    std::fs::write(&input, WATER_DIMER).unwrap();
    let registry = CalculatorRegistry::native();
    let (atoms, _) = read_atoms(&input, SpinCharge::default(), 0).unwrap();
    let sys = atoms.system(SpinCharge::new(0, 1)).unwrap();
    for method in ["eeq", "eeqbc", "gxtb"] {
        let c = ops::charges(method, &sys, &registry).unwrap();
        assert_eq!(c.values.len(), 6);
        assert!(c.values.iter().sum::<f64>().abs() < 1e-6, "{method}");
        // Oxygens negative, hydrogens positive.
        assert!(
            c.values[0] < 0.0 && c.values[1] > 0.0,
            "{method}: {:?}",
            c.values
        );
        assert_eq!(c.molden.is_some(), method == "gxtb");
    }
    let c = ops::charges("gxtb", &sys, &registry).unwrap();
    let (molden, spinors) = c.molden.unwrap();
    assert!(spinors.is_none());
    let frames = mopt_descriptors::wavefunction::read(&molden).unwrap();
    let wf = &frames[0];
    let theirs = crate::io::molden::read_molden(&molden).unwrap();
    assert_eq!(wf.n_ao(), theirs.basis.as_ref().unwrap().n_ao());
    for (mine, other) in wf.alpha.coefficients.iter().zip(&theirs.orbitals) {
        for (a, b) in mine.iter().zip(&other.coefficients) {
            assert!((a - b).abs() < 1e-15);
        }
    }
    let s_of = |atom: usize| {
        wf.shells
            .iter()
            .find(|s| s.atom == atom && s.l == 0)
            .unwrap()
            .coefficients
            .clone()
    };
    // H2 (the donor) and H5 have other contractions; the two H of the acceptor are alike.
    assert_ne!(s_of(2), s_of(4));
    for (a, b) in s_of(4).iter().zip(s_of(5)) {
        assert!((a - b).abs() < 1e-6);
    }
    let out = run_with(
        &config(&[
            input.to_str().unwrap(),
            "--charges",
            "gxtb",
            "--igm",
            "igmh",
            "--igm_spacing",
            "0.35",
        ])
        .unwrap(),
        &registry,
    )
    .unwrap();
    let html = std::fs::read_to_string(&out.written[0]).unwrap();
    for part in [
        "\"method\":\"Mulliken (g-xTB)\"",
        "\"name\":\"g-xTB orbitals\"",
        "[Molden Format]",
        "\"kind\":\"IGMH\"",
    ] {
        assert!(html.contains(part), "{part}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Molden file as the input of the page: its text is in the page, and its atoms are the
/// structure of the command (IGMH from it).
#[test]
fn a_molden_file_is_read_by_the_page() {
    let dir = scratch("molden");
    let molden = "[Molden Format]\n[Atoms] AU\nH 1 1 0.0 0.0 0.0\nH 2 1 0.0 0.0 1.4\nH 3 1 0.0 0.0 5.4\nH 4 1 0.0 0.0 6.8\n[GTO]\n1 0\ns 1 1.00\n 0.8 1.0\n\n2 0\ns 1 1.00\n 0.8 1.0\n\n3 0\ns 1 1.00\n 0.6 1.0\n\n4 0\ns 1 1.00\n 0.6 1.0\n\n[MO]\nEne= -0.5\nSpin= Alpha\nOccup= 2.0\n 1 0.55\n 2 0.55\nEne= -0.4\nSpin= Alpha\nOccup= 2.0\n 3 0.55\n 4 0.55\n";
    let input = dir.join("h4.molden");
    std::fs::write(&input, molden).unwrap();
    let out = run_with(
        &config(&[
            input.to_str().unwrap(),
            "--igm",
            "igmh",
            "--igm_spacing",
            "0.3",
        ])
        .unwrap(),
        &CalculatorRegistry::native(),
    )
    .unwrap();
    assert_eq!(out.written, vec![dir.join("h4_editor.html")]);
    let html = std::fs::read_to_string(&out.written[0]).unwrap();
    assert!(html.contains("\"name\":\"h4.molden\""));
    assert!(html.contains("\"kind\":\"IGMH\"") && html.contains("\"fragments\":[0,0,1,1]"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The structure of `smiles` built by mopt-chem (seed 0); with `hbond`, its hydrogen-bonded
/// conformer and the indices of the hydroxyl H, its O and the carbonyl O that accepts. The
/// conformer is made by turning the hydroxyl H about its C-O bond and the acceptor's group about
/// the single bond that carries it (the side without the donor), in steps of 5 degrees, to the
/// shortest H...O contact, which must be below 2.1 Angstrom (the built structure is planar, so
/// the contact lies in the plane).
fn built(smiles: &str, hbond: bool) -> (Atoms, Option<(usize, usize, usize)>) {
    let (s, _) = ops::smiles_structure(smiles, 0).unwrap();
    let mut atoms = ops::atoms_of(&s, smiles.to_string());
    if !hbond {
        return (atoms, None);
    }
    let mol = &s.molecule;
    let n = atoms.z.len();
    let neighbours = |a: usize| -> Vec<usize> {
        mol.bonds
            .iter()
            .filter_map(|b| {
                if b.a == a {
                    Some(b.b)
                } else if b.b == a {
                    Some(b.a)
                } else {
                    None
                }
            })
            .collect()
    };
    // The atoms reached from `b` without crossing the bond a-b.
    let side = |a: usize, b: usize| -> Vec<usize> {
        let mut seen = vec![false; n];
        seen[a] = true;
        seen[b] = true;
        let mut stack = vec![b];
        let mut out = vec![b];
        while let Some(v) = stack.pop() {
            for w in neighbours(v) {
                if !seen[w] && !(v == b && w == a) {
                    seen[w] = true;
                    stack.push(w);
                    out.push(w);
                }
            }
        }
        out
    };
    let (h, o) = (0..n)
        .find_map(|h| {
            let nb = neighbours(h);
            (atoms.z[h] == 1 && nb.len() == 1 && atoms.z[nb[0]] == 8).then(|| (h, nb[0]))
        })
        .unwrap();
    let c = neighbours(o).into_iter().find(|&a| a != h).unwrap();
    let (acceptor, ca) = mol
        .bonds
        .iter()
        .find_map(|b| {
            let double = b.order == mopt_chem::BondOrder::Double;
            if double && atoms.z[b.a] == 8 {
                Some((b.a, b.b))
            } else if double && atoms.z[b.b] == 8 {
                Some((b.b, b.a))
            } else {
                None
            }
        })
        .unwrap();
    // The rotor of the acceptor: a bond ca-cb whose side of ca holds the acceptor and not the
    // donor (an acyclic bond toward the donor's part of the molecule).
    let rotor = neighbours(ca)
        .into_iter()
        .filter(|&cb| cb != acceptor && atoms.z[cb] > 1)
        .map(|cb| (cb, side(cb, ca)))
        .find(|(_, moving)| {
            moving.contains(&acceptor) && !moving.contains(&h) && !moving.contains(&o)
        });
    let turned = |x: &[[f64; 3]], axis: (usize, usize), moving: &[usize], angle: f64| {
        let (p, q) = (x[axis.0], x[axis.1]);
        let u: [f64; 3] = std::array::from_fn(|k| q[k] - p[k]);
        let len = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let u = u.map(|v| v / len);
        let (sin, cos) = angle.sin_cos();
        let mut y = x.to_vec();
        for &a in moving {
            let r: [f64; 3] = std::array::from_fn(|k| x[a][k] - p[k]);
            let dot = u[0] * r[0] + u[1] * r[1] + u[2] * r[2];
            let cross = [
                u[1] * r[2] - u[2] * r[1],
                u[2] * r[0] - u[0] * r[2],
                u[0] * r[1] - u[1] * r[0],
            ];
            y[a] = std::array::from_fn(|k| {
                p[k] + r[k] * cos + cross[k] * sin + u[k] * dot * (1.0 - cos)
            });
        }
        y
    };
    let distance = |x: &[[f64; 3]]| -> f64 {
        (0..3)
            .map(|k| (x[h][k] - x[acceptor][k]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let step = 5.0_f64.to_radians();
    let mut best = (f64::INFINITY, atoms.coords.clone());
    let acceptor_turns = if rotor.is_some() { 72 } else { 1 };
    for i in 0..acceptor_turns {
        let x = match &rotor {
            Some((cb, moving)) => turned(&atoms.coords, (*cb, ca), moving, f64::from(i) * step),
            None => atoms.coords.clone(),
        };
        for j in 0..72 {
            let y = turned(&x, (c, o), &[h], f64::from(j) * step);
            let d = distance(&y);
            if d < best.0 {
                best = (d, y);
            }
        }
    }
    assert!(
        best.0 < 2.1,
        "{smiles}: shortest H...O {:.3} Angstrom",
        best.0
    );
    atoms.coords = best.1;
    (atoms, Some((h, o, acceptor)))
}

/// The smallest density of the promolecule on the segment from atom `a` to atom `b` (the
/// density at the critical point of the bond, as the promolecule gives it; Bohr inside).
fn least_density(model: &mopt_descriptors::igm::Model, x: &[[f64; 3]], a: usize, b: usize) -> f64 {
    (1..100)
        .map(|k| {
            let t = f64::from(k) / 100.0;
            let p: [f64; 3] = std::array::from_fn(|c| x[a][c] + t * (x[b][c] - x[a][c]));
            model.at(p).rho
        })
        .fold(f64::INFINITY, f64::min)
}

/// The points of the grid within `radius` (Bohr) of `centre`.
fn near(g: &mopt_descriptors::igm::IgmGrid, centre: [f64; 3], radius: f64) -> Vec<usize> {
    let grid = &g.grid;
    let mut out = Vec::new();
    for k in 0..grid.dims[2] {
        for j in 0..grid.dims[1] {
            for i in 0..grid.dims[0] {
                let p = grid.point(i, j, k);
                let d2: f64 = (0..3).map(|c| (p[c] - centre[c]).powi(2)).sum();
                if d2 <= radius * radius {
                    out.push(grid.index(i, j, k));
                }
            }
        }
    }
    out
}

fn settings_of(
    mode: mopt_chem::groups::FragmentMode,
    cutoff: mopt_descriptors::igm::DensityCutoff,
) -> IgmSettings {
    IgmSettings {
        fragments: Vec::new(),
        mode,
        density_cutoff: cutoff,
        spacing: 0.15,
        margin: 2.0,
        max_points: 600_000,
        free_atoms: mopt_descriptors::igm::FreeAtoms::Fitted,
    }
}

/// IGM of one molecule with the automatic fragments: the rigid groups. The intramolecular
/// hydrogen bonds of salicylaldehyde, of the enol of malonaldehyde and of 2-acetylphenol show in
/// dg_inter as attractive regions (sign(lambda_2) rho < 0) below the density cutoff, the
/// covalent bonds the groups cut lie above it and are hidden; the clash of the peri methyl
/// groups of 1,8-dimethylnaphthalene shows as a repulsive region (sign(lambda_2) rho > 0) that
/// the cutoff never hides. The numbers (`--nocapture`) are those of the documentation; the
/// counts of `groups` and `atoms` are compared there.
#[test]
fn igm_of_one_molecule_with_automatic_fragments() {
    use mopt_chem::groups::FragmentMode;
    use mopt_descriptors::elements::BOHR_TO_ANGSTROM;
    use mopt_descriptors::igm::{DensityCutoff, Model, DEFAULT_DENSITY_CUTOFF};
    let iso = 0.01;
    let mut hb_densities = Vec::new();
    let mut bond_densities = Vec::new();
    for (name, smiles) in [
        ("salicylaldehyde", "O=Cc1ccccc1O"),
        ("malonaldehyde enol", "O/C=C\\C=O"),
        ("2-acetylphenol", "CC(=O)c1ccccc1O"),
    ] {
        let (atoms, hb) = built(smiles, true);
        let (h, o, acceptor) = hb.unwrap();
        let x: Vec<[f64; 3]> = atoms
            .coords
            .iter()
            .map(|p| p.map(|v| v / BOHR_TO_ANGSTROM))
            .collect();
        let (g, info) = ops::igm_grid(
            &atoms,
            None,
            &settings_of(FragmentMode::Auto, DensityCutoff::Auto),
        )
        .unwrap();
        let count = info.fragment_of.iter().max().unwrap() + 1;
        assert_eq!(info.mode, "groups", "{name}");
        assert!(count >= 2, "{name}: {count}");
        // The donor's O-H and the acceptor are in different groups.
        assert_eq!(info.fragment_of[h], info.fragment_of[o]);
        assert_ne!(info.fragment_of[h], info.fragment_of[acceptor], "{name}");
        assert_eq!(info.density_cutoff, Some(DEFAULT_DENSITY_CUTOFF));
        let model = Model::new(&atoms.z, &x, &info.fragment_of, None).unwrap();
        let rho_hb = least_density(&model, &x, h, acceptor);
        let rho_cut: Vec<f64> = info
            .cut_bonds
            .iter()
            .map(|&(a, b)| least_density(&model, &x, a, b))
            .collect();
        // The hydrogen bond: attractive, kept, above the isovalue.
        let mid: [f64; 3] = std::array::from_fn(|c| 0.5 * (x[h][c] + x[acceptor][c]));
        let region = near(&g, mid, 0.5);
        let largest = region.iter().map(|&k| g.dg_inter[k]).fold(0.0, f64::max);
        let at = region
            .iter()
            .copied()
            .max_by(|&a, &b| g.dg_inter[a].total_cmp(&g.dg_inter[b]))
            .unwrap();
        assert!(largest > iso, "{name}: {largest}");
        assert!(g.sign_l2_rho[at] < 0.0, "{name}: {}", g.sign_l2_rho[at]);
        // The cut covalent bonds: hidden (below the isovalue near their middles).
        for &(a, b) in &info.cut_bonds {
            let m: [f64; 3] = std::array::from_fn(|c| 0.5 * (x[a][c] + x[b][c]));
            let shown = near(&g, m, 0.2)
                .iter()
                .map(|&k| g.dg_inter[k])
                .fold(0.0, f64::max);
            assert!(shown < iso, "{name}: bond {a}-{b} {shown}");
        }
        // Without the cutoff the cut bonds show.
        let (open, _) = ops::igm_grid(
            &atoms,
            None,
            &settings_of(FragmentMode::Auto, DensityCutoff::Off),
        )
        .unwrap();
        let (a, b) = info.cut_bonds[0];
        let m: [f64; 3] = std::array::from_fn(|c| 0.5 * (x[a][c] + x[b][c]));
        let shown = near(&open, m, 0.2)
            .iter()
            .map(|&k| open.dg_inter[k])
            .fold(0.0, f64::max);
        assert!(shown > iso, "{name}: {shown}");
        // The whole region of the cut bonds (within 0.8 Angstrom of their middles, the shell of
        // positive curvature around the core included) is gone, not only its core.
        let region_of_bonds = |g: &mopt_descriptors::igm::IgmGrid| -> (usize, f64) {
            let mut pts = std::collections::BTreeSet::new();
            for &(a, b) in &info.cut_bonds {
                let m: [f64; 3] = std::array::from_fn(|c| 0.5 * (x[a][c] + x[b][c]));
                pts.extend(
                    near(g, m, 0.8 / BOHR_TO_ANGSTROM)
                        .into_iter()
                        .filter(|&k| g.dg_inter[k] > iso),
                );
            }
            let big = pts.iter().map(|&k| g.dg_inter[k]).fold(0.0, f64::max);
            (pts.len(), big)
        };
        let (kept, kept_big) = region_of_bonds(&g);
        let (before, before_big) = region_of_bonds(&open);
        println!(
            "{name}: within 0.8 Angstrom of the cut bonds {kept} points above {iso} (largest \
             {kept_big:.4}) against {before} (largest {before_big:.4}) without the cutoff"
        );
        // What stays is a few points just above the isovalue (from the other atoms).
        assert!(
            kept * 5 < before && kept_big < 5.0 * iso && before_big > 20.0 * iso,
            "{name}: {kept} of {before} points of the cut bonds, largest {kept_big}"
        );
        let (atoms_grid, atoms_info) = ops::igm_grid(
            &atoms,
            None,
            &settings_of(FragmentMode::Atoms, DensityCutoff::Auto),
        )
        .unwrap();
        let tally = |g: &mopt_descriptors::igm::IgmGrid| {
            let mut t = (0, 0);
            for (d, s) in g.dg_inter.iter().zip(&g.sign_l2_rho) {
                if *d > iso {
                    if *s < 0.0 {
                        t.0 += 1;
                    } else {
                        t.1 += 1;
                    }
                }
            }
            t
        };
        println!(
            "{name}: groups {count} ({} bonds cut), hidden {} points; largest dg_inter of the \
             hydrogen bond {largest:.4} a.u. (sign(l2) rho {:.4}); rho on the H...O line \
             {rho_hb:.4} a.u., on the cut bonds {:?}; points above {iso}: groups {:?}, atoms \
             {:?} (attractive, repulsive; {} atom fragments)",
            info.cut_bonds.len(),
            info.hidden,
            g.sign_l2_rho[at],
            rho_cut,
            tally(&g),
            tally(&atoms_grid),
            atoms_info.fragment_of.iter().max().unwrap() + 1
        );
        // The conformer of these numbers (the example of the page's check is the first).
        println!("{}", atoms.xyz());
        hb_densities.push(rho_hb);
        bond_densities.extend(rho_cut);
    }
    // The cutoff between the two with a margin of 1.5 on either side.
    let strongest = hb_densities.iter().copied().fold(0.0, f64::max);
    let weakest = bond_densities.iter().copied().fold(f64::INFINITY, f64::min);
    println!("hydrogen bonds up to {strongest:.4} a.u., cut covalent bonds from {weakest:.4} a.u.");
    assert!(strongest * 1.5 < DEFAULT_DENSITY_CUTOFF, "{strongest}");
    assert!(weakest > 1.5 * DEFAULT_DENSITY_CUTOFF, "{weakest}");
    // 1,8-dimethylnaphthalene: the two methyl groups clash; repulsive points at the contact of
    // their closest hydrogen atoms, about the same with and without the cutoff. (A sphere of
    // 1.5 Angstrom about the middle of the two methyl carbons, as measured before, also holds
    // the shells of the ring C - methyl C bonds the groups cut, which the cutoff removes.)
    let (atoms, _) = built("Cc1cccc2cccc(C)c12", false);
    let x: Vec<[f64; 3]> = atoms
        .coords
        .iter()
        .map(|p| p.map(|v| v / BOHR_TO_ANGSTROM))
        .collect();
    let methyls: Vec<usize> = (0..atoms.z.len())
        .filter(|&a| {
            atoms.z[a] == 6
                && (0..atoms.z.len())
                    .filter(|&b| {
                        atoms.z[b] == 1
                            && (0..3)
                                .map(|c| (atoms.coords[a][c] - atoms.coords[b][c]).powi(2))
                                .sum::<f64>()
                                < 1.3 * 1.3
                    })
                    .count()
                    == 3
        })
        .collect();
    assert_eq!(methyls.len(), 2);
    let d = |a: usize, b: usize| -> f64 {
        (0..3)
            .map(|c| (atoms.coords[a][c] - atoms.coords[b][c]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let hydrogens = |c: usize| -> Vec<usize> {
        (0..atoms.z.len())
            .filter(|&b| atoms.z[b] == 1 && d(c, b) < 1.3)
            .collect()
    };
    let (ha, hb) = hydrogens(methyls[0])
        .into_iter()
        .flat_map(|a| hydrogens(methyls[1]).into_iter().map(move |b| (a, b)))
        .min_by(|p, q| d(p.0, p.1).total_cmp(&d(q.0, q.1)))
        .unwrap();
    let contact = d(ha, hb);
    let mid: [f64; 3] = std::array::from_fn(|c| 0.5 * (x[ha][c] + x[hb][c]));
    let between: [f64; 3] = std::array::from_fn(|c| 0.5 * (x[methyls[0]][c] + x[methyls[1]][c]));
    let repulsive_near = |g: &mopt_descriptors::igm::IgmGrid, at: [f64; 3], radius: f64| {
        let pts: Vec<usize> = near(g, at, radius / BOHR_TO_ANGSTROM)
            .into_iter()
            .filter(|&k| g.dg_inter[k] > iso && g.sign_l2_rho[k] > 0.0)
            .collect();
        let big = pts.iter().map(|&k| g.dg_inter[k]).fold(0.0, f64::max);
        (pts.len(), big)
    };
    let repulsive = |g: &mopt_descriptors::igm::IgmGrid| repulsive_near(g, mid, 0.6);
    for mode in [FragmentMode::Auto, FragmentMode::Atoms] {
        let (g, info) =
            ops::igm_grid(&atoms, None, &settings_of(mode, DensityCutoff::Auto)).unwrap();
        let (off, _) = ops::igm_grid(&atoms, None, &settings_of(mode, DensityCutoff::Off)).unwrap();
        let (n, big) = repulsive(&g);
        let (n_off, big_off) = repulsive(&off);
        let wide = repulsive_near(&g, between, 1.5);
        let wide_off = repulsive_near(&off, between, 1.5);
        // The clash stays red with the cutoff: the density rule never hides lambda_2 > 0, and
        // leaving out the pairs of the cut bonds (ring C - methyl C) barely touches it.
        assert!(n > 0 && big > iso, "{mode:?}: {n} ({big})");
        assert!(
            n * 10 >= n_off * 8 && big >= 0.8 * big_off,
            "{mode:?}: {n} ({big}) against {n_off} ({big_off}) without the cutoff"
        );
        let all_repulsive = g
            .dg_inter
            .iter()
            .zip(&g.sign_l2_rho)
            .filter(|(d, s)| **d > iso && **s > 0.0)
            .count();
        println!(
            "1,8-dimethylnaphthalene, {}: {} fragments, largest dg_inter {:.4} a.u.; within 0.6 \
             Angstrom of the H...H contact ({contact:.3} Angstrom) {n} repulsive points above \
             {iso} (largest {big:.4}; without the cutoff {n_off}, {big_off:.4}); within 1.5 \
             Angstrom of the middle of the methyl carbons {wide:?} (without the cutoff \
             {wide_off:?}); repulsive points in all {all_repulsive}; hidden {}",
            info.mode,
            info.fragment_of.iter().max().unwrap() + 1,
            g.dg_inter.iter().copied().fold(0.0, f64::max),
            info.hidden
        );
    }
}

/// The page with the automatic fragments of one molecule: the grid of the command says how the
/// fragments were chosen, the bonds cut and the cutoff; the page has the choice of the mode and
/// of the cutoff, and the examples of its check in a browser.
#[test]
fn the_page_with_automatic_fragments() {
    let dir = scratch("igm_auto");
    let (atoms, _) = built("O=Cc1ccccc1O", true);
    let input = dir.join("salicylaldehyde.xyz");
    std::fs::write(&input, atoms.xyz()).unwrap();
    let c = config(&[
        input.to_str().unwrap(),
        "--igm",
        "igm",
        "--igm_spacing",
        "0.3",
    ])
    .unwrap();
    assert_eq!(c.fragments, "auto");
    assert_eq!(
        c.igm_density_cutoff,
        mopt_descriptors::igm::DensityCutoff::Auto
    );
    assert!(config(&["x.xyz", "--igm_density_cutoff", "-1"]).is_err());
    let off = config(&["x.xyz", "--igm_density_cutoff", "off"]).unwrap();
    assert_eq!(
        off.igm_density_cutoff,
        mopt_descriptors::igm::DensityCutoff::Off
    );
    let out = run_with(&c, &CalculatorRegistry::native()).unwrap();
    let html = std::fs::read_to_string(&out.written[0]).unwrap();
    for part in [
        "\"fragment_mode\":\"groups\"",
        "\"density_cutoff\":0.1",
        "\"cut_bonds\":[[",
        "id=\"igm-mode\"",
        "id=\"igm-cutoff\"",
        "igmAuto: function ()",
        "function igmRecompute(fragmentsText, kind, mode)",
    ] {
        assert!(html.contains(part), "{part}");
    }
    // For a check in a browser (`window.moptEditor.demo.all()`): the page where asked.
    if let Some(to) = std::env::var_os("MOPT_MOLEDIT_PAGE") {
        std::fs::write(to, &html).unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `moledit -`: the text of a pipe is saved as `moledit_stdin.xyz` (or `.molden`) and read as
/// the input; an empty pipe and the log of a command without `-print_xyz` are refused with the
/// reason.
#[test]
fn a_pipe_is_saved_and_read_as_the_input() {
    let dir = scratch("pipe");
    let water = "3\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n";
    let two = format!("{water}{water}");
    let path = save_piped(&two, &dir).unwrap();
    assert_eq!(path, dir.join("moledit_stdin.xyz"));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), two);
    let mut c = config(&["-"]).unwrap();
    assert_eq!(c.input.as_deref(), Some(Path::new("-")));
    c.input = Some(path);
    let out = run_with(&c, &CalculatorRegistry::native()).unwrap();
    assert!(
        out.written
            .iter()
            .any(|w| w.ends_with("moledit_stdin_editor.html")),
        "{:?}",
        out.written
    );
    let molden = "[Molden Format]\n[Atoms] Angs\nO 1 8 0 0 0.117\n";
    assert_eq!(
        save_piped(molden, &dir).unwrap(),
        dir.join("moledit_stdin.molden")
    );
    let empty = save_piped("  \n", &dir).unwrap_err().to_string();
    assert!(empty.contains("empty"), "{empty}");
    // `cat atoms.xyz | moledit -` with lines of atoms alone: the count and a comment are put
    // in front, and an edit reads the file.
    let bare = "O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n";
    let path = save_piped(bare, &dir).unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        format!("3\n\n{bare}")
    );
    let mut relax = config(&["relax", "-"]).unwrap();
    relax.input = Some(path);
    run_with(&relax, &CalculatorRegistry::native()).unwrap();
    assert!(dir.join("moledit_stdin_uff.xyz").is_file());
    let log = "Symmetry: C2v\nOptimized structure file path: ./w_optimized.xyz\n";
    let why = save_piped(log, &dir).unwrap_err().to_string();
    assert!(
        why.contains("-print_xyz") && why.contains("Symmetry"),
        "{why}"
    );
    // What Windows may hand on: a byte order mark, UTF-16, CR LF.
    let plain = "3\n0 1\nO 0 0 0\n";
    let crlf = "3\r\n0 1\r\nO 0 0 0\r\n";
    assert_eq!(piped_text(crlf.as_bytes()), plain);
    let mut bom = vec![0xEF, 0xBB, 0xBF];
    bom.extend_from_slice(crlf.as_bytes());
    assert_eq!(piped_text(&bom), plain);
    let mut le = vec![0xFF, 0xFE];
    let mut be = vec![0xFE, 0xFF];
    for u in crlf.encode_utf16() {
        le.extend_from_slice(&u.to_le_bytes());
        be.extend_from_slice(&u.to_be_bytes());
    }
    assert_eq!(piped_text(&le), plain);
    assert_eq!(piped_text(&be), plain);
    let _ = std::fs::remove_dir_all(&dir);
}
