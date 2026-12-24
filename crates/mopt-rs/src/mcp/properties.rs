//! The tool `find_property`: from a question about chemistry to the tool calls that answer it.
//!
//! The recipes are data: `properties.json` next to this file, the same bytes as the table of the
//! Python server (`python/mopt_rs/mcp/properties.json`; `tests/mcp_properties.rs`). A recipe holds
//! the calls in their order with their arguments, the files with the answer, how to read it, and
//! what to be careful about. A question finds its recipes by the words it contains; the client (a
//! language model) does the rest, so that a question that finds nothing gets the list of all
//! properties to choose from.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;
use std::sync::OnceLock;

use super::paths::Sandbox;
use super::protocol::{count, get_str, object, text};
use super::schema::CommandTable;
use crate::core_infra::json::JsonValue;

/// The most recipes that a question gets.
pub const MOST: usize = 3;
/// The longest question (characters).
pub const LONGEST_QUESTION: usize = 4000;
/// The recipes as they are written.
pub const TABLE: &str = include_str!("properties.json");
/// The structure that step 0 builds from a SMILES.
const BUILT: &str = "{step0:molecule.xyz}";
const HOW: &str = "Call the tools of the steps in their order with the arguments given. A command \
tool answers with a job_id: follow it with job_wait, then read the files under read with \
job_result and resources/read. {stepN:PATTERN} stands for the path of that file of the job of \
step N, and any other {name} for what missing names. Tell the user the numbers with their units, \
the calculator, and the notes that matter for the question.";
const CHOOSE: &str = "Choose the property that the question is about from other_properties and \
call find_property with property.";

/// The table of the recipes.
fn table() -> Result<&'static JsonValue, String> {
    static PARSED: OnceLock<Result<JsonValue, String>> = OnceLock::new();
    PARSED
        .get_or_init(|| JsonValue::parse(TABLE).map_err(|e| e.to_string()))
        .as_ref()
        .map_err(Clone::clone)
}

fn list<'a>(value: &'a JsonValue, key: &str) -> &'a [JsonValue] {
    value
        .get(key)
        .and_then(JsonValue::as_array)
        .unwrap_or_default()
}

/// Whether `question` contains `word`: an English word as a word of its own (also with an s
/// behind it), any other text anywhere.
fn holds(question: &str, word: &str) -> bool {
    if !word.is_ascii() {
        return question.contains(word);
    }
    let of_word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    question.char_indices().any(|(at, _)| {
        question[at..].strip_prefix(word).is_some_and(|after| {
            let after = after.strip_prefix('s').unwrap_or(after);
            !of_word(question[..at].chars().next_back()) && !of_word(after.chars().next())
        })
    })
}

/// The recipes whose words `question` contains, those with the most of it first.
fn matching<'a>(recipes: &'a [JsonValue], question: &str) -> Vec<&'a JsonValue> {
    let question = question.to_lowercase();
    let mut found: Vec<(usize, &JsonValue)> = recipes
        .iter()
        .map(|r| {
            let score = list(r, "words")
                .iter()
                .filter_map(JsonValue::as_str)
                .filter(|w| holds(&question, w))
                .map(|w| w.chars().count() * if w.is_ascii() { 1 } else { 3 })
                .sum();
            (score, r)
        })
        .filter(|(score, _)| *score > 0)
        .collect();
    found.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
    found.into_iter().map(|(_, r)| r).collect()
}

/// `value` with the placeholders of `texts` replaced.
fn filled(value: &JsonValue, texts: &BTreeMap<&str, String>) -> JsonValue {
    match value {
        JsonValue::String(s) => s
            .strip_prefix('{')
            .and_then(|s| s.strip_suffix('}'))
            .and_then(|name| texts.get(name))
            .map_or_else(|| value.clone(), text),
        JsonValue::Array(items) => {
            JsonValue::Array(items.iter().map(|v| filled(v, texts)).collect())
        }
        JsonValue::Object(map) => JsonValue::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), filled(v, texts)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// The charge and the multiplicity that were given.
struct State {
    charge: Option<f64>,
    multiplicity: Option<f64>,
}

fn recipe(
    r: &JsonValue,
    recipes: &[JsonValue],
    texts: &BTreeMap<&str, String>,
    state: &State,
    commands: CommandTable<'_>,
) -> JsonValue {
    let needs: Vec<&str> = list(r, "needs")
        .iter()
        .filter_map(JsonValue::as_str)
        .collect();
    let missing: Vec<JsonValue> = needs
        .iter()
        .filter(|n| !texts.contains_key(*n))
        .map(text)
        .collect();
    let mut texts = texts.clone();
    let mut numbered: Vec<(usize, &JsonValue)> = list(r, "steps")
        .iter()
        .enumerate()
        .map(|(k, s)| (k + 1, s))
        .collect();
    if needs.contains(&"structure")
        && !texts.contains_key("structure")
        && texts.contains_key("smiles")
    {
        // The structure is built first (step 0).
        let build = recipes
            .iter()
            .find(|x| get_str(x, "id") == Some("structure"))
            .and_then(|x| list(x, "steps").first());
        if let Some(step) = build {
            texts.insert("structure", BUILT.to_string());
            numbered.insert(0, (0, step));
        }
    }
    let steps = numbered
        .into_iter()
        .map(|(number, step)| {
            let tool = get_str(step, "tool").unwrap_or_default();
            let mut arguments = step
                .get("arguments")
                .map_or_else(JsonValue::empty_object, |a| filled(a, &texts));
            let command = commands.iter().find(|(name, _, _, _)| *name == tool);
            if let Some(map) = arguments.as_object_mut() {
                for (name, option, value) in [
                    ("charge", "electronic_charge", state.charge),
                    ("multiplicity", "spin_multiplicity", state.multiplicity),
                ] {
                    let key = match command {
                        Some((_, _, _, options))
                            if options.iter().any(|o| o.spec.key == option) =>
                        {
                            option
                        }
                        Some(_) => continue,
                        None => name,
                    };
                    if let Some(v) = value {
                        map.entry(key.to_string()).or_insert(JsonValue::Number(v));
                    }
                }
            }
            object([
                ("step", count(number)),
                ("tool", text(tool)),
                ("arguments", arguments),
                ("read", step.get("read").cloned().unwrap_or(JsonValue::Null)),
            ])
        })
        .collect();
    let copy = |key: &str| r.get(key).cloned().unwrap_or(JsonValue::Null);
    object([
        ("property", copy("id")),
        ("title", copy("title")),
        ("steps", JsonValue::Array(steps)),
        ("answer", copy("answer")),
        ("notes", copy("notes")),
        ("missing", JsonValue::Array(missing)),
    ])
}

/// The argument `key` as a text.
fn string<'a>(args: &'a JsonValue, key: &str) -> Result<Option<&'a str>, String> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(s)) => Ok(Some(s)),
        Some(_) => Err(format!("{key} is a string")),
    }
}

/// The argument `key` as a whole number.
fn whole(args: &JsonValue, key: &str) -> Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(v)) if v.fract() == 0.0 => Ok(Some(*v)),
        Some(_) => Err(format!("{key} is a whole number")),
    }
}

/// The answer of the tool (module text).
pub fn find_property(
    sandbox: &Sandbox,
    commands: CommandTable<'_>,
    args: &JsonValue,
) -> Result<JsonValue, String> {
    let table = table()?;
    let recipes = list(table, "properties");
    let mut texts: BTreeMap<&str, String> = BTreeMap::new();
    for key in ["structure", "second_structure", "smiles", "calculator"] {
        if let Some(s) = string(args, key)? {
            texts.insert(key, s.to_string());
        }
    }
    let (question, name) = (string(args, "question")?, string(args, "property")?);
    for key in ["structure", "second_structure"] {
        if let Some(path) = texts.get(key) {
            sandbox.existing(path)?;
        }
    }
    texts.entry("calculator").or_insert_with(|| {
        get_str(table, "default_calculator")
            .unwrap_or("gxtb")
            .to_string()
    });
    let state = State {
        charge: whole(args, "charge")?,
        multiplicity: whole(args, "multiplicity")?,
    };
    let id = |r: &JsonValue| get_str(r, "id").unwrap_or_default().to_string();
    let chosen: Vec<&JsonValue> = match (name, question) {
        (Some(name), _) => vec![recipes
            .iter()
            .find(|r| get_str(r, "id") == Some(name))
            .ok_or_else(|| {
                let known: Vec<String> = recipes.iter().map(id).collect();
                format!("no property '{name}' (known: {})", known.join(", "))
            })?],
        (None, Some(q)) => {
            if q.chars().count() > LONGEST_QUESTION {
                return Err(format!(
                    "question has more than {LONGEST_QUESTION} characters"
                ));
            }
            matching(recipes, q).into_iter().take(MOST).collect()
        }
        (None, None) => Vec::new(),
    };
    let ids: Vec<String> = chosen.iter().map(|r| id(r)).collect();
    let others = recipes
        .iter()
        .filter(|r| !ids.contains(&id(r)))
        .map(|r| {
            object([
                ("property", text(id(r))),
                ("title", text(get_str(r, "title").unwrap_or_default())),
            ])
        })
        .collect();
    Ok(object([
        (
            "recipes",
            JsonValue::Array(
                chosen
                    .iter()
                    .map(|r| recipe(r, recipes, &texts, &state, commands))
                    .collect(),
            ),
        ),
        ("other_properties", JsonValue::Array(others)),
        ("how", text(if chosen.is_empty() { CHOOSE } else { HOW })),
    ]))
}
