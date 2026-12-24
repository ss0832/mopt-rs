//! `run_mapper --export RUN_DIR`: the structures and the paths of a network as one ZIP archive,
//! from the files of a run (nothing is computed):
//!
//! - `EQ/`, `TS/`, `other/`: every minimum, every transition state, and every other node
//!   (crossing points, dissociation channels, saddle points of higher order), one file each;
//! - `all_EQ.xyz`, `all_TS.xyz`: the same one after another (structures alone);
//! - `IRC/`: the paths in full, as the run wrote them;
//! - `nodes.csv`, `edges.csv`: energies, and what joins what;
//! - `README.txt`: what is in it, and what the run directory lacked.
//!
//! The button of the report writes an archive of the same form from what the page holds.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use crate::error::{MoptError, MoptResult};
use crate::io::zip::ZipWriter;
use crate::workflow::mapper::configuration::frame_extension;
use crate::workflow::mapper::network::{IrcPath, Network, NodeKind};
use crate::workflow::mapper::sqlite_store::read_sqlite;
use crate::workflow::mapper::store::{
    network_from_files, node_file_text, read_network_lenient, write_whole,
};

/// The archive in the run directory.
pub const EXPORT_FILE: &str = "mapper_structures.zip";

/// What an archive has.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exported {
    /// The archive.
    pub file: PathBuf,
    /// Minima, transition states, other nodes, paths.
    pub counts: [usize; 4],
    /// What the run directory lacked.
    pub notes: Vec<String>,
}

/// Write the archive of the run directory (or the database of a run) `source` into it.
pub fn export(source: &Path) -> MoptResult<Exported> {
    let (dir, found) = if source.is_dir() {
        (source.to_path_buf(), read_network_lenient(source)?)
    } else if source.is_file() {
        let dir = source
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        (dir, Some(read_sqlite(source)?))
    } else {
        return Err(MoptError::config(format!(
            "run_mapper --export: {} is neither a run directory nor a database file",
            source.display()
        )));
    };
    let (network, mut notes) = match found {
        Some((network, _, notes)) => (network, notes),
        None => network_from_files(&dir),
    };
    if network.nodes.is_empty() {
        return Err(MoptError::config(format!(
            "run_mapper --export: {} has no structure of a mapper run",
            dir.display()
        )));
    }
    let (bytes, counts) = archive(&network, &dir, &mut notes)?;
    let file = dir.join(EXPORT_FILE);
    write_whole(&file, &bytes)?;
    Ok(Exported {
        file,
        counts,
        notes,
    })
}

/// The archive of `network`, its paths read from `dir`.
fn archive(
    network: &Network,
    dir: &Path,
    notes: &mut Vec<String>,
) -> MoptResult<(Vec<u8>, [usize; 4])> {
    // The path peaks that stand for transition states go along (`PP/`).
    let whole = network.with_bounds()?;
    let network: &Network = &whole;
    let mut zip = ZipWriter::new();
    let mut counts = [0usize; 4];
    let mut all = [String::new(), String::new()];
    let ext = frame_extension(network.variables.is_some());
    let mut nodes = String::from("label,kind,number,energy_hartree,free_energy_hartree,file\n");
    for n in &network.nodes {
        let (place, k) = match n.kind {
            _ if n.path_peak.is_some() => ("PP", 2),
            NodeKind::Minimum => ("EQ", 0),
            NodeKind::TransitionState => ("TS", 1),
            _ => ("other", 2),
        };
        let name = format!("{place}/{}.{ext}", n.label());
        let text = node_file_text(n);
        zip.add(&name, text.as_bytes())?;
        counts[k] += 1;
        if k < 2 && network.variables.is_none() {
            all[k].push_str(&text);
            if !text.ends_with('\n') {
                all[k].push('\n');
            }
        }
        let _ = writeln!(
            nodes,
            "{},{},{},{:.12},{},{name}",
            n.label(),
            if n.path_peak.is_some() {
                "PP"
            } else {
                n.kind.tag()
            },
            n.path_peak.unwrap_or(n.number),
            n.energy,
            n.free_energy.map_or(String::new(), |g| format!("{g:.12}"))
        );
    }
    for (k, name) in ["all_EQ.xyz", "all_TS.xyz"].iter().enumerate() {
        if !all[k].is_empty() {
            zip.add(name, all[k].as_bytes())?;
        }
    }
    let label = |i: usize| {
        network
            .nodes
            .get(i)
            .map_or_else(|| "?".to_string(), |n| n.label())
    };
    let mut edges = String::from("saddle,backward,forward,path\n");
    let mut rows: Vec<(usize, [Option<usize>; 2], &IrcPath)> = Vec::new();
    rows.extend(
        network
            .ts_edges
            .iter()
            .map(|e| (e.ts, e.ends.map(Some), &e.irc)),
    );
    rows.extend(network.open_ts_edges.iter().map(|e| (e.ts, e.ends, &e.irc)));
    rows.extend(
        network
            .crossing_edges
            .iter()
            .map(|e| (e.crossing, e.ends, &e.irc)),
    );
    let mut written = std::collections::BTreeSet::new();
    for (saddle, ends, irc) in rows {
        let mut path = String::new();
        if let Some(file) = &irc.file {
            // Only files of the run directory go into the archive.
            let inside = Path::new(file)
                .components()
                .all(|c| matches!(c, Component::Normal(_)));
            let name = Path::new(file)
                .file_name()
                .map_or_else(|| file.clone(), |f| f.to_string_lossy().into_owned());
            let entry = format!("IRC/{name}");
            if !inside {
                notes.push(format!(
                    "the path of {} is outside the run directory: left out",
                    label(saddle)
                ));
            } else if written.contains(&entry) {
                path = entry;
            } else {
                match std::fs::read(dir.join(file)) {
                    Ok(data) => {
                        zip.add(&entry, &data)?;
                        written.insert(entry.clone());
                        counts[3] += 1;
                        path = entry;
                    }
                    Err(e) => notes.push(format!("the path of {} ({name}): {e}", label(saddle))),
                }
            }
        }
        let end = |e: Option<usize>| e.map_or(String::new(), label);
        let _ = writeln!(
            edges,
            "{},{},{},{path}",
            label(saddle),
            end(ends[0]),
            end(ends[1])
        );
    }
    zip.add("nodes.csv", nodes.as_bytes())?;
    zip.add("edges.csv", edges.as_bytes())?;
    let mut readme = format!(
        "Structures and paths of a network of run_mapper (mopt-rs {}).\n\n\
         EQ/     {} minima\nTS/     {} transition states\nother/, PP/  {} other nodes \
         (crossing points, dissociation channels, saddle points of higher order; PP: path peaks \
         that stand for transition states, upper bounds)\nIRC/    {} paths, in \
         full as the run wrote them\nnodes.csv  the energies (Hartree)\nedges.csv  what each \
         transition state or crossing point joins, and its path\n",
        env!("CARGO_PKG_VERSION"),
        counts[0],
        counts[1],
        counts[2],
        counts[3]
    );
    if !notes.is_empty() {
        readme.push_str("\nNotes:\n");
        for n in notes.iter() {
            let _ = writeln!(readme, "- {n}");
        }
    }
    zip.add("README.txt", readme.as_bytes())?;
    Ok((zip.finish()?, counts))
}
