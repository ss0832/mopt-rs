//! The pages of the settings files of `run_mapper`, `run_autots` and `run_automecp`
//! (`docs/source/settings_mapper.md`, `docs/source/settings_autots.md`,
//! `docs/source/settings_automecp.md`) against the code: the keys of their tables are the keys
//! the readers take (a test fails with the names of the keys that one side lacks), and every
//! example of a page is accepted by the reader of its command.
//!
//! The tables are those whose header starts with `| Block | Key |` (one key per row, the block
//! in the first cell) and, for the settings of the methods of the mapper, `| Method | Key |`.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::automecp::{self, AutomecpConfig};
use super::autots::{step_args, AutotsConfig, FirstPathMethod, PathMethod};
use super::mapper_settings::{
    MapperConfig, AUTOTS_ONLY, SHARED_BLOCK, SHARED_KEYS, SURFACE_KEYS, TOP_LEVEL_KEYS,
};
use super::mapper_values::{MOPT_KEYS, MULTIOPTPY_KEYS};
use super::nebmain_settings::NebmainConfig;
use super::option::{parser, CliOption};
use super::optmain::OptmainConfig;
use super::spec::{
    CONFSEARCH, IEIPMAIN, IRCMAIN, NEBMAIN, OPTMAIN, RUN_AUTOMECP, RUN_AUTOTS, RUN_MAPPER,
};
use crate::core_infra::json::JsonValue;
use crate::workflow::mapper::priority::KINETIC_KEYS;
use crate::workflow::mapper::{
    AfirSettings, KineticChoice, MethodRegistry, MethodSettings, RemapSettings, RrtSettings,
};
use crate::workflow::pair_search::PairMethodRegistry;

const MAPPER_PAGE: &str = include_str!("../../../../docs/source/settings_mapper.md");
const AUTOTS_PAGE: &str = include_str!("../../../../docs/source/settings_autots.md");
const AUTOMECP_PAGE: &str = include_str!("../../../../docs/source/settings_automecp.md");

/// The block of the keys of the top level in the tables.
const TOP: &str = "(top level)";

/// A row of a table: its cells, without the backticks.
type Row = Vec<String>;

/// The rows of the tables of `page` whose header starts with `| FIRST | Key |`.
fn rows(page: &str, first: &str) -> Vec<Row> {
    let header = format!("| {first} | Key |");
    let mut out = Vec::new();
    let mut inside = false;
    let mut in_code = false;
    for line in page.lines() {
        let line = line.trim();
        if line.starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            continue;
        }
        if line.starts_with(&header) {
            inside = true;
            continue;
        }
        if !line.starts_with('|') {
            inside = false;
            continue;
        }
        if !inside || line.starts_with("|---") {
            continue;
        }
        let cells: Row = line
            .trim_matches('|')
            .split('|')
            .map(|c| c.trim().replace('`', ""))
            .collect();
        assert!(
            cells.len() >= 3,
            "a row of a table with too few cells: {line}"
        );
        out.push(cells);
    }
    out
}

/// The keys of the rows of `block` (a key listed twice in a block fails).
fn keys_of(rows: &[Row], block: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for r in rows.iter().filter(|r| r[0] == block) {
        assert!(
            out.insert(r[1].clone()),
            "{block}: '{}' is listed twice",
            r[1]
        );
    }
    out
}

/// The blocks of `rows`.
fn blocks_of(rows: &[Row]) -> BTreeSet<String> {
    rows.iter().map(|r| r[0].clone()).collect()
}

fn set<'a>(keys: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
    keys.into_iter().map(str::to_string).collect()
}

/// The keys of the options of `commands`.
fn option_keys(commands: &[&[CliOption]]) -> BTreeSet<String> {
    commands
        .iter()
        .flat_map(|c| c.iter().map(|o| o.spec.key.to_string()))
        .collect()
}

/// Fails with the keys that the page (`documented`) or the code (`read`) lacks.
fn same(what: &str, documented: &BTreeSet<String>, read: &BTreeSet<String>) {
    let missing: Vec<&String> = read.difference(documented).collect();
    let extra: Vec<&String> = documented.difference(read).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "{what}: keys the code reads that the page does not list: {missing:?}; keys the page \
         lists that the code does not read: {extra:?}"
    );
}

/// Fails with the keys of `needed` (read by name by the code) that the page does not list.
fn lists(what: &str, documented: &BTreeSet<String>, needed: &BTreeSet<String>) {
    let missing: Vec<&String> = needed.difference(documented).collect();
    assert!(
        missing.is_empty(),
        "{what}: keys the code reads by name that the page does not list: {missing:?}"
    );
}

/// Fails with the keys of the page that are none of `known`.
fn within(what: &str, documented: &BTreeSet<String>, known: &BTreeSet<String>) {
    let extra: Vec<&String> = documented.difference(known).collect();
    assert!(
        extra.is_empty(),
        "{what}: keys the page lists that its reader does not take: {extra:?}"
    );
}

/// The contents of the ```json blocks of `page`.
fn examples(page: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current: Option<String> = None;
    for line in page.lines() {
        let fence = line.trim_start().starts_with("```");
        match current.take() {
            None if line.trim_start().starts_with("```json") => current = Some(String::new()),
            None => {}
            Some(text) if fence => out.push(text),
            Some(mut text) => {
                text.push_str(line);
                text.push('\n');
                current = Some(text);
            }
        }
    }
    out
}

static CASE: AtomicUsize = AtomicUsize::new(0);

/// A structure of six atoms (formaldehyde and a hydrogen molecule) as the input of a run.
const INPUT: &str = "6\n0 1\nC 0.0 0.0 0.0\nO 1.21 0.0 0.0\nH -0.55 0.94 0.0\nH -0.55 -0.94 0.0\n\
                     H 3.0 0.0 0.0\nH 3.74 0.0 0.0\n";

/// A directory of its own with the input `start.xyz` and the settings file `config.json`.
fn scratch(settings: &str) -> (PathBuf, PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "mopt_settings_docs_{}_{}",
        std::process::id(),
        CASE.fetch_add(1, Ordering::SeqCst)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("start.xyz");
    std::fs::write(&input, INPUT).unwrap();
    let cfg = dir.join("config.json");
    std::fs::write(&cfg, settings).unwrap();
    (dir, input, cfg)
}

fn text(path: &Path) -> String {
    path.display().to_string()
}

/// What a run of the mapper makes from its settings beyond [`MapperConfig::from_args`] before
/// anything is computed: the method with its `method_KEY` settings, and the kinetics.
fn mapper_parts(c: &MapperConfig, what: &str) {
    let s = &c.settings;
    let settings = MethodSettings {
        afir: s.afir.clone(),
        top_n: s.top_n,
        extra: s.method_extra.clone(),
        step2: c
            .document
            .get("step2_settings")
            .map(JsonValue::to_string_compact),
    };
    if let Err(e) = MethodRegistry::builtin().create(&s.method, &settings) {
        panic!("{what}: the method {} refuses its settings: {e}", s.method);
    }
    if s.priority.eq_ignore_ascii_case("kinetics") || s.kinetics {
        let mut options = s.priority_options.clone();
        options
            .entry("pressure".to_string())
            .or_insert_with(|| format!("{}", s.pressure));
        if let Err(e) = KineticChoice::rotation(s.temperature, &options) {
            panic!("{what}: the kinetics refuses its settings: {e}");
        }
    }
}

/// The settings file `settings` of `run_mapper` through its reader.
fn read_mapper(settings: &str, what: &str) {
    let (dir, input, cfg) = scratch(settings);
    let args = vec![text(&input), "-cfg".to_string(), text(&cfg)];
    let parsed = parser("run_mapper", RUN_MAPPER).parse(args).unwrap();
    let read = MapperConfig::from_args(&parsed, None);
    let _ = std::fs::remove_dir_all(&dir);
    match read {
        Ok(c) => mapper_parts(&c, what),
        Err(e) => panic!("{what}: run_mapper refuses the example: {e}"),
    }
}

/// The settings file `settings` of `run_autots` through its reader, and every run of every
/// step through the reader of the command of the step.
fn read_autots(settings: &str, what: &str) {
    let (dir, input, cfg) = scratch(settings);
    let args = vec![text(&input), "-cfg".to_string(), text(&cfg)];
    let parsed = parser("run_autots", RUN_AUTOTS).parse(args).unwrap();
    let result = (|| -> crate::error::MoptResult<()> {
        let c = AutotsConfig::from_args(&parsed)?;
        let order = |k: &str| JsonValue::String(k.to_string());
        for (step, run) in (0..4).flat_map(|k| c.runs(k).into_iter().map(move |r| (k, r))) {
            let inputs: [&Path; 1] = [&input];
            match step {
                0 => match c.first_method {
                    FirstPathMethod::Bias | FirstPathMethod::Bitss => {
                        OptmainConfig::from_args(&step_args(&run, &inputs, &[], &[], OPTMAIN)?)?;
                    }
                    FirstPathMethod::Interpolation(_) => {
                        NebmainConfig::from_args(&step_args(&run, &inputs, &[], &[], NEBMAIN)?)?;
                    }
                    FirstPathMethod::Pair(_) | FirstPathMethod::SingleEnded(_) => {
                        step_args(&run, &inputs, &[], &[], IEIPMAIN)?;
                    }
                },
                1 => match c.path_method {
                    PathMethod::Chain => {
                        NebmainConfig::from_args(&step_args(&run, &inputs, &[], &[], NEBMAIN)?)?;
                    }
                    PathMethod::Bitss => {
                        OptmainConfig::from_args(&step_args(&run, &inputs, &[], &[], OPTMAIN)?)?;
                    }
                },
                2 => {
                    let extra = [("saddle_order", order("1"))];
                    OptmainConfig::from_args(&step_args(&run, &inputs, &extra, &[], OPTMAIN)?)?;
                }
                _ => {
                    // The IRC, and the minimizations of its ends.
                    let extra = [("saddle_order", order("1"))];
                    let drop = ["step4b_opt_method"];
                    OptmainConfig::from_args(&step_args(&run, &inputs, &extra, &drop, OPTMAIN)?)?;
                    let end = run
                        .get("step4b_opt_method")
                        .cloned()
                        .unwrap_or_else(|| JsonValue::Array(vec![order("rsirfo_block_fsb")]));
                    let extra = [("saddle_order", order("0")), ("opt_method", end)];
                    let drop = [
                        "step4b_opt_method",
                        "intrinsic_reaction_coordinates",
                        "initial_hessian",
                    ];
                    OptmainConfig::from_args(&step_args(&run, &inputs, &extra, &drop, OPTMAIN)?)?;
                }
            }
        }
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    if let Err(e) = result {
        panic!("{what}: run_autots refuses the example: {e}");
    }
}

/// The settings file `settings` of `run_automecp` through its reader: the settings of the
/// mapper run it makes, and those through the reader of `run_mapper`.
fn read_automecp(settings: &str, what: &str) {
    let (dir, input, cfg) = scratch(settings);
    let args = vec![text(&input), "-cfg".to_string(), text(&cfg)];
    let parsed = parser("run_automecp", RUN_AUTOMECP).parse(args).unwrap();
    let result = (|| -> crate::error::MoptResult<MapperConfig> {
        let config = AutomecpConfig::from_args(&parsed)?;
        let document = JsonValue::parse(settings)?;
        let translated = automecp::mapper_document(&config, &document)?;
        let file = dir.join(automecp::MAPPER_CONFIG_FILE);
        std::fs::write(&file, translated.to_string_pretty())?;
        let args = vec![
            text(&input),
            "-cfg".to_string(),
            text(&file),
            "--output_dir".to_string(),
            automecp::MAPPER_DIR.to_string(),
        ];
        MapperConfig::from_args(&parser("run_mapper", RUN_MAPPER).parse(args)?, None)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    match result {
        Ok(c) => mapper_parts(&c, what),
        Err(e) => panic!("{what}: run_automecp refuses the example: {e}"),
    }
}

#[test]
fn the_mapper_page_lists_the_keys_the_mapper_reads() {
    let rows = rows(MAPPER_PAGE, "Block");
    let blocks = [
        TOP,
        "mapper_settings",
        SHARED_BLOCK,
        "step1_settings",
        "step2_settings",
        "step3_settings",
        "step4_settings",
        super::mapper_settings::TS_CONFORMER_BLOCK,
    ];
    same(
        "the blocks of settings_mapper.md",
        &blocks_of(&rows),
        &set(blocks),
    );
    same(
        "settings_mapper.md, the top level",
        &keys_of(&rows, TOP),
        &set(TOP_LEVEL_KEYS.iter().chain(AUTOTS_ONLY).copied()),
    );
    let mut mapper: BTreeSet<String> = set(MULTIOPTPY_KEYS.iter().chain(MOPT_KEYS).copied());
    mapper.insert("method_KEY".to_string());
    mapper.insert("priority_KEY".to_string());
    same(
        "settings_mapper.md, mapper_settings",
        &keys_of(&rows, "mapper_settings"),
        &mapper,
    );
    // The keys of MultiOptPy are marked (they are refused in -map_opt).
    for r in rows.iter().filter(|r| r[0] == "mapper_settings") {
        let marked = r.get(4).is_some_and(|m| m.starts_with("(MultiOptPy)"));
        assert_eq!(
            marked,
            MULTIOPTPY_KEYS.contains(&r[1].as_str()),
            "settings_mapper.md: '{}' is MultiOptPy's key exactly when its meaning starts \
             with (MultiOptPy)",
            r[1]
        );
    }
    same(
        "settings_mapper.md, shared_settings",
        &keys_of(&rows, SHARED_BLOCK),
        &set(SHARED_KEYS.iter().copied()),
    );
    // The step blocks: the keys that the mapper reads, sets, or drops by name, and the options
    // of the commands of the steps.
    let optmain = option_keys(&[OPTMAIN]);
    let mut step4_known = optmain.clone();
    step4_known.insert("step4b_opt_method".to_string());
    let step1 = keys_of(&rows, "step1_settings");
    let mut needed = set(SURFACE_KEYS.iter().copied());
    needed.extend(set(["manual_AFIR", "saddle_order"]));
    lists("settings_mapper.md, step1_settings", &step1, &needed);
    within("settings_mapper.md, step1_settings", &step1, &optmain);
    within(
        "settings_mapper.md, step2_settings",
        &keys_of(&rows, "step2_settings"),
        &option_keys(&[NEBMAIN]),
    );
    let step3 = keys_of(&rows, "step3_settings");
    lists(
        "settings_mapper.md, step3_settings",
        &step3,
        &set(["opt_method", "calc_exact_hess", "saddle_order"]),
    );
    within("settings_mapper.md, step3_settings", &step3, &optmain);
    let step4 = keys_of(&rows, "step4_settings");
    lists(
        "settings_mapper.md, step4_settings",
        &step4,
        &set([
            "intrinsic_reaction_coordinates",
            "step4b_opt_method",
            "calc_exact_hess",
            "saddle_order",
            "opt_method",
        ]),
    );
    within("settings_mapper.md, step4_settings", &step4, &step4_known);
    let conformers = keys_of(&rows, super::mapper_settings::TS_CONFORMER_BLOCK);
    lists(
        "settings_mapper.md, ts_conformer_settings",
        &conformers,
        &set(["ts_conformers", "confsearch_options"]),
    );
    within(
        "settings_mapper.md, ts_conformer_settings",
        &conformers,
        &option_keys(&[CONFSEARCH]),
    );
    // The lists of the code agree among themselves: the settings of the kinetic priority and
    // of priority=rrt are keys of mapper_settings.
    let kinetic: BTreeSet<String> = MOPT_KEYS
        .iter()
        .filter_map(|k| k.strip_prefix("kinetics_"))
        .map(str::to_string)
        .collect();
    same(
        "kinetics_* of MOPT_KEYS against KINETIC_KEYS",
        &kinetic,
        &set(KINETIC_KEYS.iter().copied()),
    );
    for k in RrtSettings::KEYS {
        assert!(
            MOPT_KEYS.contains(&format!("rrt_{k}").as_str()),
            "rrt_{k} is no key of mapper_settings"
        );
    }
}

/// The error of the method `name` of the mapper with the settings `extra`, if it refuses them.
fn method_error(name: &str, extra: &[(&str, &str)]) -> Option<String> {
    let extra: BTreeMap<String, String> = extra
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    if name == crate::workflow::mapper::Remap::NAME {
        return RemapSettings::parse(&extra).err().map(|e| e.to_string());
    }
    let settings = MethodSettings {
        afir: AfirSettings::default(),
        top_n: 3,
        extra,
        step2: None,
    };
    MethodRegistry::builtin()
        .create(name, &settings)
        .err()
        .map(|e| e.to_string())
}

/// Whether `error` refuses a setting as one the method does not have.
fn unknown(error: Option<&str>) -> bool {
    error.is_some_and(|m| m.contains("unknown setting") || m.contains("has no setting"))
}

#[test]
fn the_methods_of_the_mapper_page_take_the_keys_it_lists() {
    let rows = rows(MAPPER_PAGE, "Method");
    let mut methods: BTreeSet<String> = MethodRegistry::builtin().names().into_iter().collect();
    methods.insert(crate::workflow::mapper::Remap::NAME.to_string());
    same(
        "the methods of settings_mapper.md",
        &blocks_of(&rows),
        &methods,
    );
    let keys = |list: &[(&str, &str)]| set(list.iter().map(|(k, _)| *k));
    let mut addf = keys(PairMethodRegistry::default().get("addf").unwrap().keys());
    addf.extend(set(["dissociation", "dissociation_atoms"]));
    // The methods whose settings have a list in the code, and those whose readers name their
    // keys in their messages (checked by giving every key below).
    let expected: [(&str, BTreeSet<String>); 7] = [
        ("afir_ts", keys(crate::workflow::mapper::afir::KEYS)),
        (
            "nanoreactor",
            keys(crate::workflow::mapper::nanoreactor::KEYS),
        ),
        ("addf", addf),
        ("upward", set(["modes", "displacement"])),
        (
            "pairs",
            set([
                crate::workflow::mapper::method_names::BETWEEN_KEY,
                "pairs",
                "pair_neighbors",
                "attempts",
                "path_KEY",
            ]),
        ),
        ("connect", set(["path", "path_KEY", "attempts"])),
        ("remap", set(["path", "path_KEY", "peaks"])),
    ];
    for (method, read) in &expected {
        let documented = keys_of(&rows, method);
        same(
            &format!("settings_mapper.md, method {method}"),
            &documented,
            read,
        );
        // The pairs between minima are named by the method of the run.
        let base: &[(&str, &str)] = if *method == "pairs" {
            &[("between", "ds_afir")]
        } else {
            &[]
        };
        for key in documented.iter().filter(|k| !k.ends_with("_KEY")) {
            let mut extra = base.to_vec();
            extra.push((key.as_str(), "1"));
            let error = method_error(method, &extra);
            assert!(
                !unknown(error.as_deref()),
                "settings_mapper.md: the method {method} does not take method_{key}: {error:?}"
            );
        }
        let mut extra = base.to_vec();
        extra.push(("no_such_setting", "1"));
        assert!(
            unknown(method_error(method, &extra).as_deref()),
            "the method {method} takes a setting it does not have"
        );
    }
}

#[test]
fn the_autots_page_lists_the_keys_run_autots_reads() {
    let rows = rows(AUTOTS_PAGE, "Block");
    let steps = [
        "step1_settings",
        "step2_settings",
        "step3_settings",
        "step4_settings",
    ];
    let mut blocks = set([
        TOP,
        "workflow entry",
        "repeat_settings entry",
        SHARED_BLOCK,
        "every step block",
    ]);
    blocks.extend(set(steps));
    same(
        "the blocks of settings_autots.md",
        &blocks_of(&rows),
        &blocks,
    );
    let mut top = set(AUTOTS_ONLY.iter().copied());
    top.extend(set(["top_n_candidates", SHARED_BLOCK]));
    top.extend(set(steps));
    same(
        "settings_autots.md, the top level",
        &keys_of(&rows, TOP),
        &top,
    );
    // The keys that autots_workflow.rs reads of an entry of the workflow block.
    same(
        "settings_autots.md, the entries of workflow",
        &keys_of(&rows, "workflow entry"),
        &set([
            "step",
            "enabled",
            "repeat",
            "repeat_settings",
            "settings_key",
            "mode",
        ]),
    );
    same(
        "settings_autots.md, the entries of repeat_settings",
        &keys_of(&rows, "repeat_settings entry"),
        &set(["param_override"]),
    );
    same(
        "settings_autots.md, shared_settings",
        &keys_of(&rows, SHARED_BLOCK),
        &set(SHARED_KEYS.iter().copied()),
    );
    let mut known = option_keys(&[OPTMAIN, NEBMAIN, IEIPMAIN, IRCMAIN]);
    known.insert("step4b_opt_method".to_string());
    let needed: [(&str, BTreeSet<String>); 5] = [
        (
            "every step block",
            set([
                "othersoft",
                "electronic_charge",
                "spin_multiplicity",
                "unpaired_electrons",
            ]),
        ),
        (
            "step1_settings",
            set([
                "manual_AFIR",
                "use_se_gsm",
                "gnt_vec",
                "ieip_options",
                "partition",
                "neb_options",
            ]),
        ),
        ("step2_settings", set(["DMF", "NSTEP"])),
        (
            "step3_settings",
            set(["saddle_order", "frequency_analysis"]),
        ),
        (
            "step4_settings",
            set([
                "intrinsic_reaction_coordinates",
                "step4b_opt_method",
                "mode_kill",
                "mode_kill_method",
                "frequency_analysis",
                "initial_hessian",
                "saddle_order",
            ]),
        ),
    ];
    for (block, needed) in &needed {
        let documented = keys_of(&rows, block);
        lists(&format!("settings_autots.md, {block}"), &documented, needed);
        within(&format!("settings_autots.md, {block}"), &documented, &known);
    }
}

#[test]
fn the_automecp_page_lists_the_keys_run_automecp_reads() {
    let rows = rows(AUTOMECP_PAGE, "Block");
    let steps = ["step1_settings", "step2_settings", "step3_settings"];
    let mut blocks = set([TOP, "mapper_settings"]);
    blocks.extend(set(steps));
    same(
        "the blocks of settings_automecp.md",
        &blocks_of(&rows),
        &blocks,
    );
    same(
        "settings_automecp.md, the top level",
        &keys_of(&rows, TOP),
        &set(automecp::TOP_LEVEL_KEYS),
    );
    // The settings of the mapper run that the command makes or sets itself.
    let mut own = set(automecp::OWN_SETTINGS.iter().map(|(k, _)| *k));
    own.extend(set(["channels", "method", "crossing_descend"]));
    let documented = keys_of(&rows, "mapper_settings");
    same("settings_automecp.md, mapper_settings", &documented, &own);
    within(
        "settings_automecp.md, mapper_settings",
        &documented,
        &set(MOPT_KEYS.iter().copied()),
    );
    let mut known = option_keys(&[OPTMAIN]);
    known.insert("step4b_opt_method".to_string());
    for (block, needed) in [
        (
            "step1_settings",
            set([
                "electronic_charge",
                "spin_multiplicity",
                "unpaired_electrons",
                "excited_state",
            ]),
        ),
        ("step2_settings", set(["opt_method", "calc_exact_hess"])),
        (
            "step3_settings",
            set(["intrinsic_reaction_coordinates", "step4b_opt_method"]),
        ),
    ] {
        let documented = keys_of(&rows, block);
        lists(
            &format!("settings_automecp.md, {block}"),
            &documented,
            &needed,
        );
        within(
            &format!("settings_automecp.md, {block}"),
            &documented,
            &known,
        );
    }
}

#[test]
fn the_examples_of_the_settings_pages_are_accepted() {
    type Reader = fn(&str, &str);
    let pages: [(&str, &str, Reader); 3] = [
        ("settings_mapper.md", MAPPER_PAGE, read_mapper),
        ("settings_autots.md", AUTOTS_PAGE, read_autots),
        ("settings_automecp.md", AUTOMECP_PAGE, read_automecp),
    ];
    for (name, page, read) in pages {
        let found = examples(page);
        assert!(
            found.len() >= 2,
            "{name}: a minimal and a full example ({} found)",
            found.len()
        );
        for (k, example) in found.iter().enumerate() {
            assert!(
                JsonValue::parse(example).is_ok_and(|d| d.as_object().is_some()),
                "{name}: example {} is no JSON object",
                k + 1
            );
            read(example, &format!("{name}, example {}", k + 1));
        }
    }
}
