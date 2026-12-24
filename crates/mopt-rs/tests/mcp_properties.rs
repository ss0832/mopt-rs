//! Questions about chemistry to the MCP server (`find_property`): the table is that of the
//! Python server, questions find the recipe they mean (the same list as in
//! `tests/test_mcp_properties.py`), and what is given is put into the calls.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod mcp_client;

use std::path::PathBuf;

use mcp_client::{get, scratch, Client};
use mopt_rs::core_infra::json::JsonValue;

const WATER: &str = "3\n0 1\nO 0.0 0.0 0.117\nH 0.0 0.757 -0.469\nH 0.0 -0.757 -0.469\n";

fn repository(path: &str) -> String {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path);
    std::fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()))
}

fn quoted(s: &str) -> String {
    JsonValue::String(s.to_string()).to_string_compact()
}

#[test]
fn questions_are_answered_with_calls() {
    assert_eq!(
        mopt_rs::mcp::properties::TABLE,
        repository("python/mopt_rs/mcp/properties.json"),
        "copy python/mopt_rs/mcp/properties.json to crates/mopt-rs/src/mcp"
    );
    let dir = scratch("properties");
    let root = dir.join("root");
    std::fs::write(root.join("w.xyz"), WATER).unwrap();
    let mut c = Client::start(&root);
    c.initialize();
    let names = |answer: &JsonValue| -> Vec<String> {
        get(answer, &["recipes"])
            .as_array()
            .unwrap()
            .iter()
            .map(|r| get(r, &["property"]).as_str().unwrap().to_string())
            .collect()
    };
    let mut wrong = Vec::new();
    let questions = JsonValue::parse(&repository("tests/golden/mcp/questions.json")).unwrap();
    for pair in questions.as_array().unwrap() {
        let pair = pair.as_array().unwrap();
        let question = pair[0].as_str().unwrap();
        let answer = c.ok_tool(
            "find_property",
            &format!("{{\"question\": {}}}", quoted(question)),
        );
        let found = names(&answer);
        if found.first().map(String::as_str) != pair[1].as_str() {
            wrong.push(format!("{question}: {found:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");

    // The structure, the charge and the multiplicity go into the calls.
    let answer = c.ok_tool(
        "find_property",
        r#"{"property": "dipole", "structure": "w.xyz", "charge": 1, "multiplicity": 2}"#,
    );
    let steps = |answer: &JsonValue| -> Vec<(f64, String, String)> {
        get(
            &get(answer, &["recipes"]).as_array().unwrap()[0],
            &["steps"],
        )
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            (
                get(s, &["step"]).as_f64().unwrap(),
                get(s, &["tool"]).as_str().unwrap().to_string(),
                get(s, &["arguments"]).to_string_compact().replace(' ', ""),
            )
        })
        .collect()
    };
    let found = steps(&answer);
    assert_eq!(found.len(), 2);
    assert_eq!(
        found[0].2,
        r#"{"INPUT":["w.xyz"],"electronic_charge":1,"othersoft":"gxtb","spin_multiplicity":2}"#
    );
    assert!(
        found[1].2.contains("{step1:*_optimized.xyz}"),
        "{}",
        found[1].2
    );
    // From a SMILES the structure is built first.
    let answer = c.ok_tool(
        "find_property",
        r#"{"property": "dipole", "smiles": "O", "calculator": "gfn2xtb"}"#,
    );
    let found = steps(&answer);
    assert_eq!(found[0].0, 0.0);
    assert_eq!(found[0].1, "moledit");
    assert!(found[0].2.contains(r#"["smiles","O"]"#), "{}", found[0].2);
    assert!(
        found[1].2.contains("{step0:molecule.xyz}") && found[1].2.contains("gfn2xtb"),
        "{}",
        found[1].2
    );
    // Without a question the list of all; a path outside the root is refused.
    let all = c.ok_tool("find_property", "{}");
    assert!(names(&all).is_empty());
    assert!(get(&all, &["other_properties"]).as_array().unwrap().len() >= 25);
    for (args, why) in [
        (r#"{"property": "taste"}"#, "no property 'taste'"),
        (r#"{"structure": "../w.xyz"}"#, ".."),
        (r#"{"question": 3}"#, "question is a string"),
        (r#"{"charge": 0.5}"#, "charge is a whole number"),
    ] {
        let answer = c.result(
            "tools/call",
            &format!("{{\"name\": \"find_property\", \"arguments\": {args}}}"),
        );
        assert_eq!(get(&answer, &["isError"]).as_bool(), Some(true), "{args}");
        assert!(answer.to_string_compact().contains(why), "{args}");
    }
    // The prompt leads there.
    let prompt = c.result(
        "prompts/get",
        r#"{"name": "answer_question", "arguments": {"question": "Is it polar?"}}"#,
    );
    let text = prompt.to_string_compact();
    assert!(text.contains("Is it polar?") && text.contains("find_property"));
    drop(c);
    let _ = std::fs::remove_dir_all(&dir);
}
