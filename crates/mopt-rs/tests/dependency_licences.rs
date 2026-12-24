//! Every crate that mopt-rs depends on, on every platform, has a licence of the list of
//! `deny.toml`: licences that can be combined with GPL-3.0-or-later (`cargo deny check` tests the
//! same, and the texts, in the workflow `dependencies`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;
use std::process::Command;

use mopt_rs::core_infra::json::JsonValue;

/// Whether an SPDX expression can be met with licences of `allowed` alone (`A/B`, the older way
/// to write `A OR B`, too). `AND` binds closer than `OR`.
fn met(expression: &str, allowed: &[String]) -> bool {
    let spaced = expression
        .replace('/', " OR ")
        .replace('(', " ( ")
        .replace(')', " ) ");
    let tokens: Vec<&str> = spaced.split_whitespace().collect();
    let mut at = 0;
    let value = either(&tokens, &mut at, allowed);
    value && at == tokens.len()
}

fn either(t: &[&str], at: &mut usize, allowed: &[String]) -> bool {
    let mut value = both(t, at, allowed);
    while t.get(*at) == Some(&"OR") {
        *at += 1;
        value |= both(t, at, allowed);
    }
    value
}

fn both(t: &[&str], at: &mut usize, allowed: &[String]) -> bool {
    let mut value = one(t, at, allowed);
    while t.get(*at) == Some(&"AND") {
        *at += 1;
        value &= one(t, at, allowed);
    }
    value
}

fn one(t: &[&str], at: &mut usize, allowed: &[String]) -> bool {
    let Some(&first) = t.get(*at) else {
        return false;
    };
    *at += 1;
    if first == "(" {
        let value = either(t, at, allowed);
        let closed = t.get(*at) == Some(&")");
        *at += 1;
        return value && closed;
    }
    let mut name = first.to_string();
    if t.get(*at) == Some(&"WITH") {
        name = format!("{first} WITH {}", t.get(*at + 1).unwrap_or(&""));
        *at += 2;
    }
    allowed.contains(&name)
}

/// The strings of `allow = [...]` in the section `[licenses]` of `deny.toml`.
fn allowed(root: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(root.join("deny.toml")).unwrap();
    let section = text.split("[licenses]").nth(1).unwrap();
    let list = section.split("allow = [").nth(1).unwrap();
    let list = list.split(']').next().unwrap();
    list.split('"')
        .skip(1)
        .step_by(2)
        .map(String::from)
        .collect()
}

#[test]
fn expressions_are_read_as_spdx_defines_them() {
    let ok = [
        "MIT".to_string(),
        "Apache-2.0 WITH LLVM-exception".to_string(),
    ];
    for (text, want) in [
        ("MIT", true),
        ("MIT/Apache-2.0", true),
        ("GPL-2.0-only OR MIT", true),
        ("GPL-2.0-only AND MIT", false),
        ("MIT OR GPL-2.0-only AND GPL-2.0-only", true),
        ("(MIT OR GPL-2.0-only) AND GPL-2.0-only", false),
        ("Apache-2.0 WITH LLVM-exception", true),
        ("Apache-2.0", false),
        ("(MIT", false),
        ("MIT MIT", false),
        ("", false),
    ] {
        assert_eq!(met(text, &ok), want, "{text}");
    }
}

#[test]
fn every_dependency_can_be_combined_with_the_licence_of_mopt_rs() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let allowed = allowed(&root);
    assert!(allowed.contains(&"MIT".to_string()) && !allowed.contains(&"GPL-2.0-only".into()));
    let out = Command::new(env!("CARGO"))
        .args([
            "metadata",
            "--format-version",
            "1",
            "--locked",
            "--all-features",
        ])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc = JsonValue::parse(&String::from_utf8(out.stdout).unwrap()).unwrap();
    let packages = doc.get("packages").unwrap().as_array().unwrap();
    assert!(packages.len() > 50, "{} packages", packages.len());
    let mut wrong = Vec::new();
    for p in packages {
        let text = |key: &str| p.get(key).and_then(JsonValue::as_str).unwrap_or("");
        if !met(text("license"), &allowed) {
            wrong.push(format!(
                "{} {}: '{}'",
                text("name"),
                text("version"),
                text("license")
            ));
        }
        let source = text("source");
        assert!(
            source.is_empty()
                || source.starts_with("registry+https://github.com/rust-lang/crates.io-index"),
            "{} comes from {source}",
            text("name")
        );
    }
    assert!(
        wrong.is_empty(),
        "licences that deny.toml does not allow: {wrong:?}"
    );
}
