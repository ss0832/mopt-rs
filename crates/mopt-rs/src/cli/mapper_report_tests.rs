//! Tests of the report of `run_mapper`: the view of a small network (what is shown, the
//! populations, the lowest-barrier heights, the parts drawn without scripts), the page and its
//! data, the page written again from a run directory, and the landmark map of a larger network.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used)]

use super::*;
use crate::domain::{positions, Angstrom, Element, MolecularSystem, SpinCharge, Units};
use crate::workflow::mapper::network::{
    ElectronicState, IrcPath, IrcSide, Level, NodeKind, Origin, TsEdge,
};
use crate::workflow::mapper::network_json::to_json;

fn triangle(x: f64) -> MolecularSystem {
    MolecularSystem::new(
        vec![Element::from_atomic_number(18).unwrap(); 3],
        &positions::<Angstrom>(&[[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [x, 3.3, 0.1 * x]]),
        SpinCharge::default(),
        None,
    )
    .unwrap()
}

fn node(kind: NodeKind, x: f64, kcal: f64) -> Node {
    let sys = triangle(x);
    let state = ElectronicState::of(&sys, 0);
    Node::new(
        kind,
        Level::Exploration,
        sys.into(),
        kcal * Units::KCAL_MOL_TO_HARTREE,
        state,
        Origin::default(),
    )
}

/// Minima 0 (0), 1 (2), 2 (5), 3 (30, joined to nothing); transition states 4 (between 0 and 1
/// at 10, with an IRC), 5 (1-2 at 8), 6 (0-2 at 20).
fn network() -> Network {
    let mut net = Network::new(vec![Element::from_atomic_number(18).unwrap(); 3]);
    for (x, e) in [(1.9, 0.0), (2.6, 2.0), (3.4, 5.0), (5.0, 30.0)] {
        net.add_node(node(NodeKind::Minimum, x, e)).unwrap();
    }
    let h = Units::KCAL_MOL_TO_HARTREE;
    for (x, e, a, b) in [(2.2, 10.0, 0, 1), (3.0, 8.0, 1, 2), (2.7, 20.0, 0, 2)] {
        let ts = net.add_node(node(NodeKind::TransitionState, x, e)).unwrap();
        let irc = if ts == 4 {
            IrcPath {
                sides: vec![
                    IrcSide {
                        name: "backward".to_string(),
                        arc_lengths: vec![0.1, 0.5, 1.0],
                        energies: vec![9.0 * h, 4.0 * h, 0.5 * h],
                        end: "converged".to_string(),
                        transverse: Vec::new(),
                    },
                    IrcSide {
                        name: "forward".to_string(),
                        arc_lengths: vec![0.1, 0.6],
                        energies: vec![9.5 * h, 2.5 * h],
                        end: "converged".to_string(),
                        transverse: Vec::new(),
                    },
                ],
                file: Some("paths/TS000004_irc.xyz".to_string()),
                possible_bifurcations: Vec::new(),
            }
        } else {
            IrcPath::default()
        };
        net.add_ts_edge(TsEdge {
            id: 0,
            level: Level::Exploration,
            ts,
            ends: [a, b],
            barriers: [(e - [0.0, 2.0, 5.0][a]) * h, (e - [0.0, 2.0, 5.0][b]) * h],
            imaginary_wavenumber: Some(-50.0),
            irc,
            job: None,
        })
        .unwrap();
    }
    net
}

#[test]
fn the_view_shows_the_minima_their_links_and_the_lowest_barriers() {
    let net = network();
    let view = View::new(&net, ReportOptions::default());
    assert_eq!(view.minima, vec![0, 1, 2, 3]);
    assert_eq!(view.saddles, vec![5, 4, 6]);
    assert_eq!(view.hidden, [0, 0, 0]);
    // The tree: 1-2 (8) and 0-1 (10); from 0, 2 is reached over 10 (not the 20 of 0-2).
    let reach: Vec<Option<f64>> = view.reach.iter().map(|r| r.map(|e| view.rel(e))).collect();
    assert!((reach[1].unwrap() - 10.0).abs() < 1e-9);
    assert!((reach[2].unwrap() - 10.0).abs() < 1e-9);
    assert_eq!(reach[3], None);
    // Two groups of connected stationary points: minima 0-2 with their transition states, and
    // minimum 3 alone.
    assert_eq!(
        view.components,
        vec![
            Some(0),
            Some(0),
            Some(0),
            Some(1),
            Some(0),
            Some(0),
            Some(0)
        ]
    );
    assert_eq!(view.component_members(), vec![vec![0, 1, 2], vec![3]]);
    // Populations of the energies, summing to one, the lowest the largest.
    let total: f64 = view.populations.iter().sum();
    assert!((total - 1.0).abs() < 1e-12 && view.populations[0] > view.populations[1]);
    // The IRC of TS4 from end 0 (negative arc lengths) through the TS (0) to end 1.
    let link = *view.link_of(4).unwrap();
    let p = view.profile(&link);
    assert_eq!(p.first().map(|q| q.0), Some(-1.0));
    assert!(p.contains(&(0.0, view.rel_of(4))));
    assert_eq!(view.profiles.len(), 1);
    // The graph has a place for every node shown; the map too (exact scaling).
    assert_eq!(view.layout.len(), 7);
    let map = view.map.as_ref().unwrap();
    assert_eq!(map.places.len(), 7);
    // Shares of the spread, largest first, at most one in all.
    assert!(map.shares.windows(2).all(|w| w[0] >= w[1] - 1e-12));
    assert!(map.shares.iter().sum::<f64>() <= 1.0 + 1e-9);
    // A window of 6 kcal/mol leaves out minimum 3 and every transition state.
    let window = ReportOptions::parse(&["energy_window=6".to_string()]).unwrap();
    let part = View::new(&net, window);
    assert_eq!((part.minima.len(), part.links.len()), (3, 0));
    assert_eq!(part.hidden, [1, 3, 0]);
    // Two minima drawn: the disconnectivity graph has two leaves, the merge of 0 and 1.
    let two = ReportOptions::parse(&["figure_minima=2".to_string()]).unwrap();
    let view = View::new(&net, two);
    let leaves = view
        .drawn
        .basins
        .iter()
        .filter(|b| b.minimum.is_some())
        .count();
    assert_eq!(leaves, 2);
    let (minima, links, saddles) = view.figure_part();
    assert_eq!((minima, saddles), (vec![0, 1], vec![4]));
    assert_eq!(links.len(), 1);
}

#[test]
fn every_path_keeps_its_curve_when_the_page_is_full() {
    // Many links with an IRC of 200 points each and a budget far below them: each keeps a curve,
    // thinned alike, with its ends, its highest point and the transition state.
    let mut net = network();
    let h = Units::KCAL_MOL_TO_HARTREE;
    let side = |name: &str| IrcSide {
        name: name.to_string(),
        arc_lengths: (1..=100).map(|i| 0.05 * f64::from(i)).collect(),
        energies: (1..=100)
            .map(|i| (10.0 - 0.09 * f64::from(i)) * h)
            .collect(),
        end: "converged".to_string(),
        transverse: Vec::new(),
    };
    for e in &mut net.ts_edges {
        e.irc.sides = vec![side("backward"), side("forward")];
    }
    let o = ReportOptions::parse(&["profile_points=30".to_string()]).unwrap();
    let view = View::new(&net, o);
    assert_eq!(view.profiles.len(), 3);
    for (k, p) in &view.profiles {
        assert!((5..=12).contains(&p.len()), "link {k}: {}", p.len());
        assert!((p[0].0 + 5.0).abs() < 1e-9 && (p[p.len() - 1].0 - 5.0).abs() < 1e-9);
        assert!(p.iter().any(|q| q.0 == 0.0), "link {k}");
    }
}

#[test]
fn the_structures_and_paths_of_a_run_are_one_archive() {
    let net = network();
    let dir = std::env::temp_dir().join(format!("mopt_mapper_zip_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("paths")).unwrap();
    std::fs::write(
        dir.join("reaction_network.json"),
        to_json(&net, JsonValue::empty_object()).to_string_pretty(),
    )
    .unwrap();
    std::fs::write(dir.join("paths/TS000004_irc.xyz"), "3\nts\nAr 0 0 0\n").unwrap();
    let x = crate::cli::mapper_export::export(&dir).unwrap();
    assert_eq!(x.counts, [4, 3, 0, 1]);
    let bytes = std::fs::read(&x.file).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    for name in [
        "EQ/EQ0.xyz",
        "EQ/EQ3.xyz",
        "TS/TS2.xyz",
        "IRC/TS000004_irc.xyz",
        "all_EQ.xyz",
        "all_TS.xyz",
        "nodes.csv",
        "edges.csv",
        "README.txt",
    ] {
        assert!(text.contains(name), "{name}");
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(crate::cli::mapper_export::export(&dir).is_err());
}

#[test]
fn the_page_of_the_end_waits_for_the_other_files_of_the_run() {
    let net = network();
    let dir = std::env::temp_dir().join(format!("mopt_mapper_end_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut report = MapperReport::new(&dir, "test", "lj", "settings", ReportOptions::default())
        .with_end_later();
    let end = ExplorationEnd {
        reason: Some("nothing is left to do".to_string()),
        interrupted: false,
    };
    report.on_finish(&net, &end).unwrap();
    assert!(!report.path().exists());
    report.write_end(&net, Ok(&end)).unwrap();
    let page = std::fs::read_to_string(report.path()).unwrap();
    assert!(page.contains("The run ended: nothing is left to do"));
    report
        .write_end(&net, Err(&MoptError::calc("the program failed")))
        .unwrap();
    let page = std::fs::read_to_string(report.path()).unwrap();
    assert!(page.contains("The run stopped with an error") && page.contains("the program failed"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_page_holds_its_figures_tables_and_data() {
    let net = network();
    let view = View::new(&net, ReportOptions::default());
    let data = JsonValue::parse(&view.data()).unwrap();
    assert_eq!(data.get("minima").and_then(JsonValue::as_usize), Some(4));
    let ids = data.get("id").and_then(JsonValue::as_array).unwrap();
    assert_eq!(ids.len(), 7);
    let tree = data
        .get("edges")
        .and_then(|e| e.get("tree"))
        .and_then(JsonValue::as_array)
        .unwrap();
    let on: usize = tree.iter().filter_map(JsonValue::as_usize).sum();
    assert_eq!(on, 2);
    // An IRC path of the run directory is put in the page.
    let dir = std::env::temp_dir().join(format!("mopt_mapper_irc_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("paths")).unwrap();
    std::fs::write(
        dir.join("paths/TS000004_irc.xyz"),
        "3\nback\nAr 0 0 0\nAr 3.8 0 0\nAr 1.9 3.3 0\n3\nts\nAr 0 0 0\nAr 3.8 0 0\nAr 2.2 3.3 0\n",
    )
    .unwrap();
    let mut view = view;
    view.load_ircs(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(view.ircs.len(), 1);
    assert!(view
        .data()
        .contains("\"irc_xyz\":{\"1\":\"3\\nback\\nAr 0.00000"));
    // Beyond the lines that the page holds as text, a path is packed: it is still in the page.
    let mut packed = View::new(
        &net,
        ReportOptions::parse(&["irc_lines=0".to_string()]).unwrap(),
    );
    std::fs::create_dir_all(dir.join("paths")).unwrap();
    std::fs::write(
        dir.join("paths/TS000004_irc.xyz"),
        "3\nback\nAr 0 0 0\nAr 3.8 0 0\nAr 1.9 3.3 0\n3\nts\nAr 0 0 0\nAr 3.8 0 0\nAr 2.2 3.3 0\n",
    )
    .unwrap();
    packed.load_ircs(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(packed.ircs.is_empty());
    assert_eq!(packed.packed_ircs.len(), 1);
    assert!(packed.data().contains("\"irc_z\":{\"1\":\""));
    // What is packed are the frames written compactly: they come back as the thinned text.
    let packed_text = packed.packed_ircs.values().next().unwrap();
    assert!(!packed_text.is_empty() && !packed_text.contains(' '));
    // The structures beyond those the page has as text are packed too, every one by default,
    // so that any node can be shown and saved; with no room for them they are left out.
    let few = View::new(
        &net,
        ReportOptions::parse(&["structures=2".to_string()]).unwrap(),
    );
    assert_eq!(few.structures.len(), 2);
    assert_eq!(
        few.structures.len() + few.packed_structures.len(),
        few.minima.len() + few.saddles.len()
    );
    assert!(few.data().contains("\"model_z\":{\""));
    assert!((0..net.nodes.len()).all(|id| few.has_structure(id)));
    let none_packed = View::new(
        &net,
        ReportOptions::parse(&[
            "structures=2".to_string(),
            "structure_packed_atoms=0".to_string(),
        ])
        .unwrap(),
    );
    assert!(none_packed.packed_structures.is_empty());
    assert!(!none_packed.data().contains("model_z"));
    // With no room for packed paths either, it is left out.
    let mut none = View::new(
        &net,
        ReportOptions::parse(&["irc_lines=0".to_string(), "irc_packed_lines=0".to_string()])
            .unwrap(),
    );
    none.load_ircs(&dir);
    assert!(none.ircs.is_empty() && none.packed_ircs.is_empty());
    let report = MapperReport::new(
        Path::new("."),
        "test",
        "lj",
        "settings",
        ReportOptions::default(),
    );
    let html = page(&report, &view, "The run ended.", true, &[], None);
    assert!(!html.contains("Missing information"));
    for part in [
        "data-view=\"map\"",
        "data-view=\"graph\"",
        "data-view=\"dg\"",
        "data-view=\"diagram\"",
        "data-node=\"4\"",
        "id=\"network-data\"",
        "window.moptViewer",
        "data-get=\"node:0\"",
        "data-get=\"irc:1\"",
        "data-view-choice=\"circle\"",
        "data-canvas=\"circle\"",
        "id=\"path-save\"",
        "id=\"path-play\"",
        "data-z=\"full\"",
        // Over the whole screen: the figures with the panel of the chosen node.
        ".explore.is-full #details",
    ] {
        assert!(html.contains(part), "{part}");
    }
    // The page can be moved on its own: what it holds is saved from it, and nothing in it
    // links to a file of the run directory.
    for link in ["href=\"structures/", "href=\"paths/", "href=\"jobs/"] {
        assert!(!html.contains(link), "{link}");
    }
    assert!(!html.contains("NaN") && !html.contains("=\"inf") && !html.contains("=\"-inf"));
    // One species has no profile.
    assert!(!html.contains("id=\"profile\"") && !html.contains("#profile"));
    // The chemical species: the four minima are arrangements of three argon atoms that are
    // not bonded, one species of four conformers, and no transition state joins two species.
    let species = view.species();
    assert_eq!(species.len(), 1);
    assert_eq!(species[0].smiles, "[Ar].[Ar].[Ar]");
    assert_eq!(species[0].members, vec![0, 1, 2, 3]);
    for part in [
        "id=\"species\"",
        "<code>[Ar].[Ar].[Ar]</code>",
        "No transition state shown joins two species.",
        "1 species among the 4 minima shown; 3 transition state(s) shown join conformers",
        "<a href=\"#species\">Species</a>",
    ] {
        assert!(html.contains(part), "{part}");
    }
    assert_eq!(
        data.get("species")
            .and_then(JsonValue::as_array)
            .map(|a| a.len()),
        Some(1)
    );
    // Nothing in the data ends the script element it is in.
    let start = html.find("id=\"network-data\">").unwrap();
    let end = start + html[start..].find("</script>").unwrap();
    assert!(!html[start..end].contains("</"));
}

/// The path of the page matches equivalent atoms by their element and bonds and interpolates by
/// molecules (the functions run in a browser; a run of them on structures of an exploration is
/// recorded in the changelog), and the viewer lets it know the radii its bonds come from.
#[test]
fn the_path_code_matches_by_molecules_and_the_viewer_tells_its_radii() {
    let script = crate::cli::mapper_report_script::NETWORK_SCRIPT;
    for part in [
        "function matched(p, q)",
        "function jointColours(",
        "function hungarian(",
        "function principalAxes(",
        "function between(a, b, t)",
        "atoms: between(last.atoms, first, t / steps)",
        "function lowestPaths(a, b, count, mode, first, net)",
        "function fillStrip(strip, start, steps)",
        "function structureSvg(atoms, view)",
        "data-focus-all",
        "var ALL_STEPS",
    ] {
        assert!(script.contains(part), "{part}");
    }
    assert!(!script.contains("atoms of one element may have changed"));
    assert!(crate::cli::autots_report::VIEWER.contains("radius: RADIUS"));
}

/// `draw()` of a figure declares no `var` of the figure's own state: a `var` is hoisted to the
/// whole function, so one named `ox` (2.4.0, the labels pushed apart) hid the offsets of the
/// figure from everything drawn before it, and the circles of the species, the surface behind the
/// map, the curved IRC links and the bands of the layers were drawn at NaN.
#[test]
fn the_drawing_of_a_figure_keeps_the_figure_state_in_view() {
    let script = crate::cli::mapper_report_script::NETWORK_SCRIPT;
    let figure = script.find("function Figure(").expect("Figure");
    let start = figure
        + script[figure..]
            .find("    function draw() {")
            .expect("draw");
    let end = start + script[start..].find("\n    }\n").expect("end of draw");
    let body = &script[start..end];
    let state = [
        "ox", "oy", "s", "W", "H", "sFit", "has", "idx", "xs", "ys", "many", "hsAt", "groups",
    ];
    let mut declared = Vec::new();
    for (at, _) in body.match_indices("var ") {
        let statement = body[at + 4..].split(';').next().unwrap_or("");
        for part in statement.split(',') {
            let name = part.split('=').next().unwrap_or("").trim();
            if state.contains(&name) {
                declared.push(name.to_string());
            }
        }
    }
    assert!(declared.is_empty(), "draw() declares {declared:?}");
}

#[test]
fn the_page_is_written_again_from_a_run_directory() {
    let dir = std::env::temp_dir().join(format!("mopt_mapper_report_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let net = network();
    std::fs::write(
        dir.join(NETWORK_FILE),
        to_json(&net, JsonValue::empty_object()).to_string_pretty(),
    )
    .unwrap();
    std::fs::write(
        dir.join(RUN_SETTINGS_FILE),
        "{\"report_options\": [\"unit=kj\", \"temperature=500\"]}",
    )
    .unwrap();
    // The settings of the run, then those of the command line (a later key wins); a setting
    // that cannot be read is a note, not a failure.
    let (file, notes) = rewrite(
        &dir,
        &[
            "temperature=400".to_string(),
            "file=again.html".to_string(),
            "colour=red".to_string(),
        ],
    )
    .unwrap();
    assert_eq!(file, dir.join("again.html"));
    assert!(notes.iter().any(|n| n.contains("colour")), "{notes:?}");
    // The IRC path of TS0 is named but not in the directory; the calculator is not recorded.
    assert!(
        notes.iter().any(|n| n.contains("IRC path file")),
        "{notes:?}"
    );
    assert!(notes.iter().any(|n| n.contains("calculator")), "{notes:?}");
    let html = std::fs::read_to_string(&file).unwrap();
    assert!(html.contains("kJ/mol") && html.contains("Boltzmann, T = 400 K"));
    assert!(html.contains("had not ended") && html.contains("Missing information"));
    // Only what is not a directory fails.
    assert!(rewrite(&dir.join("missing"), &[]).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_page_is_written_from_the_database_of_a_run() {
    use crate::workflow::mapper::sqlite_store::{SqliteStore, SQLITE_FILE};
    use crate::workflow::mapper::store::NetworkStore;
    let dir = std::env::temp_dir().join(format!("mopt_mapper_report_db_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let net = network();
    SqliteStore.write(&net, &JsonValue::Null, &dir).unwrap();
    let (file, notes) = rewrite(&dir.join(SQLITE_FILE), &["file=db.html".to_string()]).unwrap();
    assert_eq!(file, dir.join("db.html"));
    let html = std::fs::read_to_string(&file).unwrap();
    for part in ["data-view=\"graph\"", "EQ3", "TS0"] {
        assert!(html.contains(part), "{part}");
    }
    // What the database lacks is a note: the settings file and the IRC file are not there.
    assert!(
        notes.iter().any(|n| n.contains("settings.json")),
        "{notes:?}"
    );
    // A file that is not a database is a note too, and the structures beside it are shown.
    std::fs::write(dir.join("broken.sqlite"), "not a database").unwrap();
    let (_, notes) = rewrite(&dir.join("broken.sqlite"), &[]).unwrap();
    assert!(
        notes.iter().any(|n| n.contains("could not be read")),
        "{notes:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_damaged_run_directory_still_gives_a_page() {
    use crate::workflow::mapper::store::{network_from_files, FileStore, NetworkStore};
    let dir = std::env::temp_dir().join(format!("mopt_mapper_damaged_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let net = network();
    // The files of a run: structures, tables, network file.
    FileStore.write(&net, &JsonValue::Null, &dir).unwrap();
    // A node that cannot be read (EQ2) and a layout of another version: the rest is shown,
    // without the two transition states of EQ2.
    let mut doc = to_json(&net, JsonValue::empty_object());
    let m = doc.as_object_mut().unwrap();
    m.insert("version".to_string(), JsonValue::Number(99.0));
    if let Some(JsonValue::Array(nodes)) = m.get_mut("nodes") {
        if let Some(JsonValue::Object(n)) = nodes.get_mut(2) {
            n.remove("coords_bohr");
        }
    }
    std::fs::write(dir.join(NETWORK_FILE), doc.to_string_pretty()).unwrap();
    let (file, notes) = rewrite(&dir, &[]).unwrap();
    assert!(notes.iter().any(|n| n.contains("node 2")), "{notes:?}");
    assert!(
        notes.iter().any(|n| n.contains("layout version 99")),
        "{notes:?}"
    );
    let left_out = notes
        .iter()
        .filter(|n| n.contains("transition-state edge"))
        .count();
    assert_eq!(left_out, 2, "{notes:?}");
    let html = std::fs::read_to_string(&file).unwrap();
    assert!(html.contains("Missing information") && html.contains("TS0") && html.contains("EQ3"));
    // A network file that is not JSON: the structures and ts_edges.csv of the run.
    std::fs::write(dir.join(NETWORK_FILE), "{ not json").unwrap();
    let (_, notes) = rewrite(&dir, &[]).unwrap();
    assert!(
        notes.iter().any(|n| n.contains("could not be read")),
        "{notes:?}"
    );
    let (from_files, file_notes) = network_from_files(&dir);
    assert!(file_notes.is_empty(), "{file_notes:?}");
    assert_eq!((from_files.nodes.len(), from_files.ts_edges.len()), (7, 3));
    assert_eq!(from_files.nodes[4].label(), "TS0");
    // An empty directory: a page that says what is missing.
    let empty = dir.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let (page_file, notes) = rewrite(&empty, &[]).unwrap();
    assert!(page_file.is_file());
    assert!(
        notes.iter().any(|n| n.contains("No structure")),
        "{notes:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_saddle_point_of_higher_order_is_shown_in_the_panel() {
    // A saddle point of order 2 above the network: one of its modes descends to two transition
    // states, the other to a transition state and to a descent that did not settle.
    let mut net = network();
    let mut saddle = node(NodeKind::HigherSaddle { order: 2 }, 2.4, 35.0);
    saddle.frequencies = Some(vec![30.0]);
    saddle.index_wavenumbers = Some(vec![-412.5, -98.3]);
    let sp = net.add_node(saddle).unwrap();
    for (mode, ends) in [(0, [Some(4), Some(5)]), (1, [Some(6), None])] {
        net.add_saddle_edge(crate::workflow::mapper::network::SaddleEdge {
            id: 0,
            level: Level::Exploration,
            saddle: sp,
            mode,
            wavenumber: None,
            ends,
            job: None,
        })
        .unwrap();
    }
    let view = View::new(&net, ReportOptions::default());
    let marks = view.higher_saddles();
    assert_eq!(marks.len(), 1);
    assert_eq!(marks[0].order, 2);
    assert_eq!(
        marks[0].descents,
        vec![(0, [Some(4), Some(5)]), (1, [Some(6), None])]
    );
    // Its structure is in the page, as those of the nodes of the figures.
    assert!(view.structures.contains_key(&sp));
    let data = view.data();
    for part in [
        "\"order\":[2]",
        "\"job\":[-1]",
        "\"desc\":[[[0,4,5],[1,6,-1]]]",
        "\"names\":{\"4\":\"TS",
        "\"imag\":[[-412.5,-98.3]]",
    ] {
        assert!(data.contains(part), "{part} in {data}");
    }
    let report = MapperReport::new(
        Path::new("."),
        "test",
        "lj",
        "settings",
        ReportOptions::default(),
    );
    let html = page(&report, &view, "The run ended.", true, &[], None);
    // The row of its table saves its structure and opens its panel.
    assert!(html.contains(&format!("<tr data-node=\"{sp}\" tabindex=\"0\">")));
    assert!(html.contains(&format!("data-get=\"node:{sp}\"")));
    assert!(html.contains("function higher(hk, jump)"));
}

#[test]
fn a_large_network_is_mapped_by_landmarks() {
    // 61 minima in a chain joined by 60 transition states; landmark scaling above 20.
    let mut net = Network::new(vec![Element::from_atomic_number(18).unwrap(); 3]);
    for k in 0..61 {
        net.add_node(node(
            NodeKind::Minimum,
            1.0 + 0.05 * k as f64,
            0.1 * k as f64,
        ))
        .unwrap();
    }
    let h = Units::KCAL_MOL_TO_HARTREE;
    for k in 0..60 {
        let ts = net
            .add_node(node(
                NodeKind::TransitionState,
                1.025 + 0.05 * k as f64,
                0.1 * k as f64 + 1.0,
            ))
            .unwrap();
        net.add_ts_edge(TsEdge {
            id: 0,
            level: Level::Exploration,
            ts,
            ends: [k, k + 1],
            barriers: [1.0 * h, 0.9 * h],
            imaginary_wavenumber: None,
            irc: IrcPath::default(),
            job: None,
        })
        .unwrap();
    }
    let options =
        ReportOptions::parse(&["map_exact=20".to_string(), "map_landmarks=10".to_string()])
            .unwrap();
    let view = View::new(&net, options);
    assert!(view.map_method.starts_with("landmark"));
    let map = view.map.as_ref().unwrap().plane(0, 1);
    assert_eq!(map.len(), 121);
    // The chain is a line: its ends are the farthest apart on the map.
    let d = |a: usize, b: usize| {
        ((map[a][0] - map[b][0]).powi(2) + (map[a][1] - map[b][1]).powi(2)).sqrt()
    };
    assert!(d(0, 59) > d(0, 30) && d(0, 30) > d(0, 5));
    // The lowest-barrier height of the far end: the highest transition state on the way.
    let last = view.reach[59].map(|e| view.rel(e)).unwrap();
    assert!((last - (0.1 * 58.0 + 1.0)).abs() < 1e-9);
    // The table of the 61 minima is folded as the jobs are beyond 60 rows; that of the 60
    // transition states is not.
    let report = MapperReport::new(
        Path::new("."),
        "test",
        "lj",
        "settings",
        ReportOptions::default(),
    );
    let html = page(&report, &view, "The run ended.", true, &[], None);
    assert!(html.contains(
        "<details class=\"table-fold\"><summary>The 61 minima</summary><div class=\"pager needs-js\" data-pager=\"minima\">"
    ));
    assert!(!html.contains("transition states</summary>"));
    assert_eq!(html.matches("</details></section>").count(), 1);
}

#[test]
fn the_species_are_drawn_as_a_graph() {
    // Water, its conformer with another angle, and hydrogen beside an oxygen atom: two
    // species (three minima), joined by one transition state; another transition state joins
    // the two conformers of water.
    let elements = vec![
        Element::parse_token("O").unwrap(),
        Element::parse_token("H").unwrap(),
        Element::parse_token("H").unwrap(),
    ];
    let structure = |xyz: [[f64; 3]; 3]| -> crate::workflow::mapper::Configuration {
        MolecularSystem::new(
            elements.clone(),
            &positions::<Angstrom>(&xyz),
            SpinCharge::default(),
            None,
        )
        .unwrap()
        .into()
    };
    let water = |half_angle: f64| {
        let (s, c) = (0.96 * half_angle.sin(), 0.96 * half_angle.cos());
        structure([[0.0, 0.0, 0.0], [s, c, 0.0], [-s, c, 0.0]])
    };
    let apart = structure([[0.0, 0.0, 0.0], [3.0, 0.37, 0.0], [3.0, -0.37, 0.0]]);
    let between = structure([[0.0, 0.0, 0.0], [1.6, 0.45, 0.0], [1.6, -0.45, 0.0]]);
    let h = Units::KCAL_MOL_TO_HARTREE;
    let mut net = Network::new(elements.clone());
    let mut add = |kind: NodeKind, system: crate::workflow::mapper::Configuration, kcal: f64| {
        let state = ElectronicState {
            charge: 0,
            multiplicity: 1,
            excited_state: 0,
        };
        net.add_node(Node::new(
            kind,
            Level::Exploration,
            system,
            kcal * h,
            state,
            Origin::default(),
        ))
        .unwrap()
    };
    let a = add(NodeKind::Minimum, water(0.91), 0.0);
    let b = add(NodeKind::Minimum, water(0.80), 1.0);
    let c = add(NodeKind::Minimum, apart, 40.0);
    let ts_ab = add(NodeKind::TransitionState, water(0.86), 3.0);
    let ts_ac = add(NodeKind::TransitionState, between, 90.0);
    for (ts, ends, top) in [(ts_ab, [a, b], 3.0), (ts_ac, [a, c], 90.0)] {
        let low = |k: usize| [0.0, 1.0, 40.0][k];
        net.add_ts_edge(TsEdge {
            id: 0,
            level: Level::Exploration,
            ts,
            ends,
            barriers: [(top - low(ends[0])) * h, (top - low(ends[1])) * h],
            imaginary_wavenumber: Some(-500.0),
            irc: IrcPath::default(),
            job: None,
        })
        .unwrap();
    }
    let view = View::new(&net, ReportOptions::default());
    let species = view.species();
    assert_eq!(
        species
            .iter()
            .map(|s| (s.smiles.as_str(), s.members.len()))
            .collect::<Vec<_>>(),
        vec![("O", 2), ("[H][H].[O]", 1)]
    );
    let report = MapperReport::new(
        Path::new("."),
        "test",
        "lj",
        "settings",
        ReportOptions::default(),
    );
    let html = page(&report, &view, "The run ended.", true, &[], None);
    for part in [
        "Graph of the species",
        "class=\"species-graph\"",
        // A node is dragged, and the edge of its two species follows.
        "data-s=\"0\" tabindex=\"0\" class=\"species-node\"",
        "data-a=\"0\" data-b=\"1\" tabindex=\"0\" class=\"species-edge\"",
        "Drag a node to move it (its edges follow), drag elsewhere to move the view",
        "svg.querySelectorAll('g.species-edge')",
        "<title>S1: O (2 conformer(s), the lowest EQ0 at 0.00)</title>",
        "<title>S2: [H][H].[O] (1 conformer(s), the lowest EQ2 at 40.00)</title>",
        // The edge of the two species: their one transition state, at 90 kcal/mol.
        "<title>TS1: the lowest of 1 transition state(s) between S1 and S2</title>",
        "2 species among the 3 minima shown; 1 transition state(s) shown join conformers",
    ] {
        assert!(html.contains(part), "{part}");
    }
    // The energy profile of the species: the choice of two of them, and its script.
    for part in [
        "<a href=\"#profile\">Profile</a>",
        "<section class=\"card glass\" id=\"profile\">",
        "<option value=\"0\" selected>S1 · O · 0.00 (EQ0)</option>",
        "<option value=\"1\" selected>S2 · [H][H].[O] · 40.00 (EQ2)</option>",
        "function speciesNet()",
        "function levelFigure(all, shown, zero, pics, others)",
        "function saveProfile(kind)",
        // The path between two minima has a level diagram of its own.
        "function pathPoints(start, steps)",
        // The kinetics of chosen paths, of minima or of species.
        "<section class=\"card glass\" id=\"kinetics-paths\">",
        "<option value=\"species\">species (SMILES)</option>",
        "function Contraction(n, w)",
        "function computeKinetics()",
        "class=\"path-levels\"",
        "function saveLevels(kind, svg, pts, ref, name)",
    ] {
        assert!(html.contains(part), "{part}");
    }
    // The tables of the run directory: the lowest conformer of every species, and the lowest
    // transition state between every two with its height above those.
    let [table, states] = species_tables(&view).unwrap();
    let rows: Vec<&str> = table.lines().collect();
    assert_eq!(rows.len(), 3);
    assert!(
        rows[1].starts_with("S1,\"O\",EQ0,0.0000000000,0.0000,2,EQ0 EQ1"),
        "{}",
        rows[1]
    );
    assert!(
        rows[2].starts_with("S2,\"[H][H].[O]\",EQ2,") && rows[2].ends_with(",40.0000,1,EQ2"),
        "{}",
        rows[2]
    );
    let rows: Vec<&str> = states.lines().collect();
    assert_eq!(rows.len(), 2);
    assert!(
        rows[1].starts_with("S1,S2,\"O\",\"[H][H].[O]\",TS1,")
            && rows[1].ends_with(",90.0000,90.0000,50.0000,40.0000,1"),
        "{}",
        rows[1]
    );
    assert_eq!(html.matches("class=\"species-node\"").count(), 2);
    assert_eq!(html.matches("class=\"species-edge\"").count(), 1);
    // The figures of the whole network, and the places where the script draws those of the
    // species and groups chosen; the list of the species, the groups, and the focus view.
    assert_eq!(
        html.matches("<figure data-species-figure=\"-1\">").count(),
        2
    );
    for part in [
        "data-filtered=\"dg\"",
        "data-filtered=\"diagram\"",
        "data-species-picker",
        "data-group-select",
        "data-view-choice=\"focus\"",
        "data-view=\"focus\"",
        "data-species-row=\"1\"",
        "data-pair=\"0 1\"",
        "history.replaceState",
    ] {
        assert!(html.contains(part), "{part}");
    }
    // The controls of 2.1.1 stay beside them: the species alone in all figures (the select
    // above them), the disconnectivity graph and the energy diagram of each species beside
    // those of the whole network (figures of the two conformers of water, a line for the
    // species of one minimum), the two forms of the circle, and the legend of the circle that
    // shows or hides each species.
    for part in [
        "<select data-species-select aria-label=\"The species shown in the figures\">\
         <option value=\"-1\">All species</option><option value=\"0\">S1 · O (2)</option>\
         <option value=\"1\">S2 · [H][H].[O] (1)</option>",
        "data-circle-mode=\"one\">One circle</button>",
        "data-circle-mode=\"species\">A circle per species</button>",
        "data-circle-legend",
        "data-circle-species",
        "S1 · <code>O</code>: 2 conformer(s)",
    ] {
        assert!(html.contains(part), "{part}");
    }
    assert_eq!(
        html.matches("<figure data-species-figure=\"0\" hidden>")
            .count(),
        2
    );
    assert_eq!(
        html.matches("<p class=\"note\" data-species-figure=\"1\" hidden>")
            .count(),
        2
    );
    // The groups: one of the three minima (all joined), and one of the two species.
    let data = JsonValue::parse(&view.data()).unwrap();
    let component: Vec<f64> = data
        .get("component")
        .and_then(JsonValue::as_array)
        .unwrap()
        .iter()
        .filter_map(JsonValue::as_f64)
        .collect();
    assert_eq!(component, vec![0.0; 5]);
    assert_eq!(view.species_groups(&species), vec![0, 0]);
    // Transition path theory between the species: water (its two conformers at equilibrium
    // among themselves) to H2 + O over TS1, each species named by its most stable conformer.
    let mut analysed = View::new(&net, ReportOptions::default());
    analysed.analyse();
    let html = page(&report, &analysed, "The run ended.", true, &[], None);
    for part in [
        "<h4>Between chemical species</h4>",
        "<h4>Pathways of the net flux between species</h4>",
        "<h4>Most probable paths between species</h4>",
        "<td>S1 (EQ0) –TS1→ S2 (EQ2)</td>",
        // The energies as in the other tables of the analysis (no trailing zeros).
        "<tr><td>S2</td><td>EQ2 (40 kcal/mol)</td><td><code>[H][H].[O]</code></td></tr>",
        "function speciesLevel(net, states, a, b, mod, most)",
        "function speciesFigure(p, sp, en, top)",
        "data-tpt-profile=",
    ] {
        let at = html.find("<h4>Between chemical species</h4>").unwrap_or(0);
        let excerpt: String = html[at..].chars().take(2500).collect();
        assert!(html.contains(part), "{part}\n{excerpt}");
    }
    let data = JsonValue::parse(&analysed.data()).unwrap();
    let s = data
        .get("analysis")
        .and_then(|a| a.get("species_tpt"))
        .expect("the theory between species");
    let ints = |key: &str| -> Vec<f64> {
        s.get(key)
            .and_then(JsonValue::as_array)
            .unwrap()
            .iter()
            .filter_map(JsonValue::as_f64)
            .collect()
    };
    assert_eq!(ints("species"), vec![0.0, 1.0]);
    assert_eq!(ints("lowest"), vec![0.0, 2.0]);
    assert_eq!((ints("a"), ints("b")), (vec![0.0], vec![1.0]));
    assert_eq!(ints("counts"), vec![1.0]);
    // The two conformers of water 1e-7 kcal/mol apart: the axes of their figures span 0.001
    // kcal/mol, and no two labels of a tick are the same.
    let mut close = net.clone();
    if let Some(n) = close.nodes.get_mut(b) {
        n.energy = 1e-7 * Units::KCAL_MOL_TO_HARTREE;
    }
    let only: std::collections::HashSet<usize> = [a, b].into_iter().collect();
    let pair = View::of(&close, ReportOptions::default(), Some(&only));
    for svg in [disconnectivity_graph(&pair), energy_diagram(&pair)] {
        let labels: Vec<&str> = svg
            .split("class=\"tick\"")
            .skip(1)
            .filter_map(|t| t.split('>').nth(1)?.split('<').next())
            .collect();
        let distinct: std::collections::HashSet<&&str> = labels.iter().collect();
        assert!(
            labels.len() >= 2 && distinct.len() == labels.len(),
            "{labels:?}"
        );
    }
    assert!(html.contains("data-circle-mode=\"one\""));
    assert!(html.contains("data-circle-mode=\"species\""));
    // The view of one species has its minima and what joins them alone, with the energies
    // of the whole network.
    let only: std::collections::HashSet<usize> = [b, c].into_iter().collect();
    let part = View::of(&net, ReportOptions::default(), Some(&only));
    assert_eq!(part.minima, vec![b, c]);
    assert!(part.links.is_empty());
    assert_eq!(part.low, view.low);
}

#[test]
fn the_populations_of_a_kinetics_are_shown_with_their_source() {
    use super::super::mapper_kinetics::{
        kinetic_populations, queue_populations_text, KINETICS_DIR, QUEUE_POPULATIONS_FILE,
        SUMMARY_FILE,
    };
    use super::super::mapper_report_data::{KineticRun, PopulationChoice};
    use crate::workflow::mapper::priority::PriorityPopulations;
    let net = network();
    let dir = std::env::temp_dir().join(format!("mopt_mapper_pop_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(KINETICS_DIR)).unwrap();
    // Without a kinetics: Boltzmann.
    assert!(kinetic_populations(&dir, None, PopulationChoice::Auto, None).is_none());
    // The kinetic priority before job 0: everything still in EQ1.
    let queue = PriorityPopulations {
        solver: "rcmc".to_string(),
        score: "population".to_string(),
        time: 1e-9,
        temperature: 300.0,
        job: 0,
        at_end: false,
        finished_jobs: 0,
        states: vec![
            (0, "EQ0".to_string(), 0.1),
            (1, "EQ1".to_string(), 0.85),
            (2, "EQ2".to_string(), 0.05),
        ],
    };
    std::fs::write(
        dir.join(QUEUE_POPULATIONS_FILE),
        queue_populations_text(&queue),
    )
    .unwrap();
    let k = kinetic_populations(&dir, None, PopulationChoice::Auto, None).unwrap();
    assert_eq!(k.label(), "RCMC, t = 1e-9 s");
    let mut view = View::new(&net, ReportOptions::default());
    let boltzmann = view.populations.clone();
    view.set_kinetics(k);
    assert_eq!(view.populations, vec![0.1, 0.85, 0.05, 0.0]);
    assert_eq!(view.boltzmann, boltzmann);
    // The network has no jobs: the kinetics is of it.
    assert_eq!(view.stale_kinetics(), None);
    let data = JsonValue::parse(&view.data()).unwrap();
    assert_eq!(
        data.get("pop_label").and_then(JsonValue::as_str),
        Some("RCMC, t = 1e-9 s")
    );
    assert!(data.get("boltz").and_then(JsonValue::as_array).is_some());
    let report = MapperReport::new(&dir, "test", "lj", "settings", ReportOptions::default());
    let html = page(&report, &view, "The run ended.", true, &[], None);
    for part in [
        "<th>population (RCMC, t = 1e-9 s)</th><th>population (Boltzmann, T = 298.15 K)</th>",
        "Populations: RCMC, t = 1e-9 s at 300 K, from the kinetic priority of the queue",
        "<td class=\"num\">85.0 %</td>",
    ] {
        assert!(html.contains(part), "{part}");
    }
    assert!(!html.contains("data-stale-kinetics"));
    // The kinetics at the end of the run after one job, newer than the queue: it is shown, at
    // the time asked for, and it is older than a network of two jobs.
    std::fs::write(
        dir.join(KINETICS_DIR).join(SUMMARY_FILE),
        r#"{"format": "mopt-rs mapper kinetics", "version": 1, "computed": true, "jobs": 1,
           "solver_used": "propagate", "settings": {"temperature_K": 300, "solver": "propagate"},
           "times_s": [1e-6, 1e-3, 1],
           "states": [{"node": 0, "label": "EQ0", "populations": [0.2, 0.5, 0.7]},
                      {"node": 1, "label": "EQ1", "populations": [0.8, 0.5, 0.3]}]}"#,
    )
    .unwrap();
    let summary = super::super::mapper_kinetics::read_summary(&dir).unwrap();
    let end = kinetic_populations(&dir, Some(&summary), PopulationChoice::Auto, None).unwrap();
    assert_eq!(end.label(), "kinetics (propagate), t = 1e0 s");
    assert_eq!(end.by_node.get(&0), Some(&0.7));
    let early =
        kinetic_populations(&dir, Some(&summary), PopulationChoice::Auto, Some(2e-3)).unwrap();
    assert_eq!((early.time, early.by_node.get(&0)), (1e-3, Some(&0.5)));
    let queue_only =
        kinetic_populations(&dir, Some(&summary), PopulationChoice::Queue, None).unwrap();
    assert_eq!(queue_only.run, KineticRun::Queue { job: 0 });
    assert!(kinetic_populations(&dir, Some(&summary), PopulationChoice::Boltzmann, None).is_none());
    let mut later = net.clone();
    for id in 0..2 {
        later
            .jobs
            .push(crate::workflow::mapper::network::JobRecord {
                id,
                node: 0,
                method: "afir".to_string(),
                task: format!("task {id}"),
                description: String::new(),
                status: JobStatus::Done,
                new_nodes: Vec::new(),
                new_edges: Vec::new(),
                found_new: false,
                found_lower: false,
                trajectory: None,
            });
    }
    let mut view = View::new(&later, ReportOptions::default());
    view.set_kinetics(end);
    assert_eq!(view.stale_kinetics(), Some(1));
    let html = page(&report, &view, "The run ended.", true, &[], Some(&summary));
    assert!(html.contains("data-stale-kinetics"), "stale");
    assert!(html.contains("population (kinetics (propagate), t = 1e0 s)"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_settings_on_the_page_have_no_directories() {
    let text = r#"{"INPUT": ["/data/runs/start.xyz", "rel/start.xyz"],
        "config_file": "C:/work/config.json",
        "mapper_options": ["goal=/data/runs/goal.xyz", "rng_seed=1", "stop=a/b"],
        "step1_settings": {"NSTEP": 300, "othersoft": "gfn0xtb"}}"#;
    let shown = settings_for_page(text);
    assert!(
        !shown.contains("/data") && !shown.contains("C:/work"),
        "{shown}"
    );
    for kept in [
        "\"start.xyz\"",
        "\"rel/start.xyz\"",
        "\"config.json\"",
        "\"goal=goal.xyz\"",
        "\"rng_seed=1\"",
        "\"stop=a/b\"",
        "300",
        "gfn0xtb",
    ] {
        assert!(shown.contains(kept), "{kept}: {shown}");
    }
    // Text that is not JSON is shown as it is.
    assert_eq!(settings_for_page("not json"), "not json");
}

/// The network analyses: transition path theory from the lowest minimum to the lowest other one
/// (one species, no inputs), the slow relaxations, the clusters, the maps, in the data and the
/// page; options that turn them off; the same numbers every time.
#[test]
fn the_page_has_the_network_analyses() {
    let net = network();
    let mut view = View::new(&net, ReportOptions::default());
    view.analyse();
    let a = view.analysis.as_ref().unwrap();
    let r = a.reaction.as_ref().unwrap();
    assert_eq!((r.a.clone(), r.b.clone()), (vec![0], vec![1]));
    // Minimum 3 is joined to nothing: the part of the start is 0, 1, 2.
    assert_eq!(r.states, vec![0, 1, 2]);
    let q = &r.tpt.forward;
    assert_eq!((q[0], q[1]), (0.0, 1.0));
    assert!(q[2] > 0.0 && q[2] < 1.0);
    assert!(r.tpt.rate > 0.0 && !r.pathways.is_empty() && !r.ranked.is_empty());
    assert!(r.spans.iter().all(Option::is_some));
    let products = r.products.as_ref().unwrap();
    assert!(products.whole && products.value > 0.0);
    // The energies of the analyses are those of the data of the page.
    let digits = view.options.unit.digits() + 2;
    let written: f64 = format!("{:.*}", digits, view.rel_of(view.minima[1]))
        .parse()
        .unwrap();
    assert_eq!(a.energies[1], written);
    assert_eq!(a.clusters.len(), 1);
    // Three minima joined by three links: two merges of each kind.
    assert_eq!((a.clusters[0].1.len(), a.clusters[0].2.len()), (2, 2));
    let s = a.spectral.as_ref().unwrap();
    assert_eq!(s.states, vec![0, 1, 2]);
    assert!(s.modes.rates[0] > 0.0);
    assert_eq!(a.maps.len(), 4);
    let data = JsonValue::parse(&view.data()).unwrap();
    let an = data.get("analysis").unwrap();
    for key in [
        "axis",
        "kt",
        "ln_pre",
        "temperature",
        "clusters",
        "tpt",
        "pcca",
        "maps",
    ] {
        assert!(an.get(key).is_some(), "{key}");
    }
    let tpt = an.get("tpt").unwrap();
    for key in [
        "states", "a", "b", "forward", "backward", "edges", "lf", "lb", "ln_total", "rate",
        "into_b", "pathways", "ranked", "time", "products",
    ] {
        assert!(tpt.get(key).is_some(), "tpt.{key}");
    }
    for m in ["pca", "tsne", "umap", "gtm"] {
        let x = an
            .get("maps")
            .and_then(|v| v.get(m))
            .and_then(|v| v.get("x"))
            .and_then(JsonValue::as_array)
            .unwrap();
        assert_eq!(x.len(), 7, "{m}");
    }
    let report = MapperReport::new(
        Path::new("."),
        "test",
        "lj",
        "settings",
        ReportOptions::default(),
    );
    let html = page(&report, &view, "The run ended.", true, &[], None);
    for part in [
        "id=\"analysis\"",
        "<a href=\"#analysis\">Analysis</a>",
        "id=\"tpt-result\"",
        "Most probable paths",
        "Pathways of the net flux",
        "data-colour-by",
        "data-map-method",
        "window.moptReport = {",
        "checkKinetics",
        "window.moptReportCore",
    ] {
        assert!(html.contains(part), "{part}");
    }
    assert!(!html.contains("NaN"));
    let start = html.find("id=\"network-data\">").unwrap();
    let end = start + html[start..].find("</script>").unwrap();
    assert!(!html[start..end].contains("</"));
    // The same numbers every time.
    let mut again = View::new(&net, ReportOptions::default());
    again.analyse();
    assert_eq!(again.data(), view.data());
    // Turned off.
    let off = ReportOptions::parse(&["analysis=off".to_string(), "maps=none".to_string()]).unwrap();
    let mut view = View::new(&net, off);
    view.analyse();
    let a = view.analysis.as_ref().unwrap();
    assert!(a.reaction.is_none() && a.spectral.is_none() && a.maps.is_empty());
    // Options that are read and refused.
    let o = ReportOptions::parse(&[
        "maps=tsne,umap".to_string(),
        "tpt_start=EQ1".to_string(),
        "tpt_end=EQ0,EQ2".to_string(),
        "pcca_sets=3".to_string(),
        "tpt_time=1e-3".to_string(),
        "seed=7".to_string(),
    ])
    .unwrap();
    assert_eq!(o.maps, vec!["tsne".to_string(), "umap".to_string()]);
    assert_eq!((o.tpt_start.len(), o.tpt_end.len()), (1, 2));
    assert_eq!((o.pcca_sets, o.tpt_time, o.seed), (Some(3), Some(1e-3), 7));
    for bad in [
        "maps=foo",
        "pcca_sets=1",
        "pcca_sets=11",
        "tpt_time=-1",
        "analysis=maybe",
    ] {
        assert!(ReportOptions::parse(&[bad.to_string()]).is_err(), "{bad}");
    }
    let mut chosen = View::new(&net, o);
    chosen.analyse();
    let r = chosen.analysis.as_ref().unwrap().reaction.as_ref().unwrap();
    assert_eq!((r.a.clone(), r.b.clone()), (vec![1], vec![0, 2]));
    assert_eq!(r.time.as_ref().map(|t| t.0), Some(1e-3));
}
