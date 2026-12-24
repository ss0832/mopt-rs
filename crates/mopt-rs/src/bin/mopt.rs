//! `mopt` — command-line entry point of mopt-rs: `mopt <command> [options]`, or one of the ten
//! command names when the binary is invoked under that name (`optmain ...`).
//!
//! MultiOptPy: `Entrypoints/core.py` (the command entry points).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![forbid(unsafe_code)]

/// The pages of the documentation (`docs/*.md` of this crate, the copies of `docs/source/*.md` that
/// `tools/docs/sync_package_docs.py` makes: a published crate has only what is inside it), which
/// `mopt mcp` serves as resources wherever the binary runs (`crates/mopt-rs/tests/mcp_server.rs`
/// checks that every page is here).
const DOCS: &[(&str, &str)] = &[
    ("api", include_str!("../../docs/api.md")),
    ("architecture", include_str!("../../docs/architecture.md")),
    ("benchmarks", include_str!("../../docs/benchmarks.md")),
    ("bde", include_str!("../../docs/bde.md")),
    (
        "bias_optimization",
        include_str!("../../docs/bias_optimization.md"),
    ),
    (
        "bias_potentials",
        include_str!("../../docs/bias_potentials.md"),
    ),
    ("calculators", include_str!("../../docs/calculators.md")),
    ("changelog", include_str!("../../docs/changelog.md")),
    ("chemistry", include_str!("../../docs/chemistry.md")),
    ("cli_reference", include_str!("../../docs/cli_reference.md")),
    (
        "coordinate_systems",
        include_str!("../../docs/coordinate_systems.md"),
    ),
    (
        "descriptor_catalogue",
        include_str!("../../docs/descriptor_catalogue.md"),
    ),
    ("descriptors", include_str!("../../docs/descriptors.md")),
    (
        "electron_transfer",
        include_str!("../../docs/electron_transfer.md"),
    ),
    (
        "energy_decomposition",
        include_str!("../../docs/energy_decomposition.md"),
    ),
    (
        "excited_states",
        include_str!("../../docs/excited_states.md"),
    ),
    (
        "high_index_saddles",
        include_str!("../../docs/high_index_saddles.md"),
    ),
    ("irc", include_str!("../../docs/irc.md")),
    ("kinetics", include_str!("../../docs/kinetics.md")),
    (
        "kinetics_beyond_tst",
        include_str!("../../docs/kinetics_beyond_tst.md"),
    ),
    ("mapper", include_str!("../../docs/mapper.md")),
    ("mapper_design", include_str!("../../docs/mapper_design.md")),
    ("mcp", include_str!("../../docs/mcp.md")),
    ("model_ligands", include_str!("../../docs/model_ligands.md")),
    ("moledit", include_str!("../../docs/moledit.md")),
    ("migration", include_str!("../../docs/migration.md")),
    (
        "migration_optimizers",
        include_str!("../../docs/migration_optimizers.md"),
    ),
    (
        "migration_paths",
        include_str!("../../docs/migration_paths.md"),
    ),
    (
        "migration_safeguards",
        include_str!("../../docs/migration_safeguards.md"),
    ),
    (
        "migration_surfaces",
        include_str!("../../docs/migration_surfaces.md"),
    ),
    (
        "migration_vibrations",
        include_str!("../../docs/migration_vibrations.md"),
    ),
    (
        "migration_workflows",
        include_str!("../../docs/migration_workflows.md"),
    ),
    (
        "molecular_dynamics",
        include_str!("../../docs/molecular_dynamics.md"),
    ),
    ("oniom", include_str!("../../docs/oniom.md")),
    ("open_issues", include_str!("../../docs/open_issues.md")),
    ("optimization", include_str!("../../docs/optimization.md")),
    (
        "python_workflows",
        include_str!("../../docs/python_workflows.md"),
    ),
    ("quickstart", include_str!("../../docs/quickstart.md")),
    (
        "reaction_paths",
        include_str!("../../docs/reaction_paths.md"),
    ),
    ("running", include_str!("../../docs/running.md")),
    ("searches", include_str!("../../docs/searches.md")),
    (
        "settings_automecp",
        include_str!("../../docs/settings_automecp.md"),
    ),
    (
        "settings_autots",
        include_str!("../../docs/settings_autots.md"),
    ),
    (
        "settings_mapper",
        include_str!("../../docs/settings_mapper.md"),
    ),
    ("vibrations", include_str!("../../docs/vibrations.md")),
];

/// The exit code after a second Ctrl-C (128 + SIGINT, as a shell reports a process that the
/// signal ended).
const EXIT_SECOND_INTERRUPT: i32 = 130;

fn main() {
    // Before anything computes: results that do not depend on the number of threads.
    mopt_rs::core_infra::parallelism::deterministic_linear_algebra();
    let argv: Vec<String> = std::env::args().collect();
    // `mopt mcp [--root DIR]`: the Model Context Protocol server over stdio.
    if argv.get(1).map(String::as_str) == Some("mcp") {
        std::process::exit(mopt_rs::mcp::main_with_docs(&argv[2..], DOCS));
    }
    // Ctrl-C (and SIGTERM, which a queueing system sends at the time limit): the first asks
    // every run of the process to stop at its next safe point, the second exits at once.
    // Without a handler the run goes on as before, so a failure to install it is not fatal.
    let _ = ctrlc::set_handler(|| {
        if mopt_rs::core_infra::interrupt::request("Ctrl-C") {
            eprintln!(
                "Interrupt received: the run stops at its next safe point and can be continued \
                 with --restart RUN_DIR. Press Ctrl-C again to exit at once."
            );
        } else {
            eprintln!("Second interrupt: exiting at once.");
            std::process::exit(EXIT_SECOND_INTERRUPT);
        }
    });
    std::process::exit(mopt_rs::cli::main_from_argv(&argv));
}
