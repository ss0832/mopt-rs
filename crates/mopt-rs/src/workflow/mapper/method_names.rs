//! The names of the ways of exploring that `run_mapper` takes in `method` (`mapper_settings`
//! of the settings file, or `-map_opt method=NAME`), and how each is made from the methods of
//! the registry ([`super::method::MethodRegistry`]).
//!
//! From 2.4.0 a run names its way of exploring; there is no default. The names:
//!
//! - From one minimum at a time: `afir_ts` (pairs of atoms or molecules pushed together by an
//!   artificial force, [`super::afir::AfirTs`]), `se_gsm` and `gnt` (the same pairs, each
//!   followed by the single-ended growing string or the growing Newton trajectory from the
//!   minimum: `afir_ts` with `method_step1`), `addf`, `nanoreactor`, `upward`.
//! - Between minima (two or more inputs): `ds_afir`, `gsm`, `fsm`, `ieip`, `idpp`, `geodesic`
//!   ([`super::pairs::MinimaPairs`]): the inputs are joined pair by pair, and every minimum
//!   found on the way is paired with the known ones.
//! - Towards a goal: `connect`; a method of a Python class: `python:MODULE:CLASS`.
//!
//! Letters may be in any case, and `-` stands for `_` (`DS-AFIR`, `se-gsm`).
//!
//! MultiOptPy: no counterpart (new in mopt-rs; MultiOptPy's mapper has the AFIR method only).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;

use crate::error::{MoptError, MoptResult};

/// The ways of exploring one minimum at a time, with what each does.
pub const ONE_MINIMUM: [(&str, &str); 6] = [
    (
        "afir_ts",
        "pairs of atoms (or molecules) of the minimum pushed together by an artificial force",
    ),
    (
        "se_gsm",
        "the single-ended growing string from the minimum along each pair of atoms",
    ),
    (
        "gnt",
        "the growing Newton trajectory from the minimum along each pair of atoms",
    ),
    ("addf", "the anharmonic downward distortions of the minimum"),
    ("nanoreactor", "dynamics in a shrinking and growing sphere"),
    ("upward", "saddle points of higher order above the minimum"),
];

/// The ways of exploring between minima (two or more inputs), with what each does.
pub const BETWEEN_MINIMA: [(&str, &str); 6] = [
    (
        "ds_afir",
        "the double-sphere artificial force between two minima",
    ),
    ("gsm", "the growing string between two minima"),
    ("fsm", "the freezing string between two minima"),
    ("ieip", "the improved elastic image pair between two minima"),
    (
        "idpp",
        "the image-dependent pair potential path between two minima, relaxed by the chain of \
         step 2 when step2_settings are given",
    ),
    (
        "geodesic",
        "the geodesic path between two minima, relaxed by the chain of step 2 when \
         step2_settings are given",
    ),
];

/// The setting of [`super::pairs::MinimaPairs`] that carries the name of the method between
/// minima (`ds_afir`, `gsm`, ...).
pub const BETWEEN_KEY: &str = "between";

/// `name` in lower case with `-` as `_`.
pub fn plain(name: &str) -> String {
    name.trim().to_ascii_lowercase().replace('-', "_")
}

/// The name of a method between minima in [`BETWEEN_MINIMA`] (`dsafir` is `ds_afir`), if
/// `name` is one.
pub fn between_minima(name: &str) -> Option<&'static str> {
    let p = plain(name);
    let p = if p == "dsafir" {
        "ds_afir".to_string()
    } else {
        p
    };
    BETWEEN_MINIMA.iter().map(|(n, _)| *n).find(|n| *n == p)
}

/// The choices, for messages.
pub fn choices() -> String {
    let names = |list: &[(&str, &str)]| list.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ");
    format!(
        "from one minimum at a time: {}; between minima (two or more inputs): {}; towards a \
         goal: connect (with goal=FILE); a method of a Python class: python:MODULE:CLASS",
        names(&ONE_MINIMUM),
        names(&BETWEEN_MINIMA)
    )
}

/// The method of the registry that the name `given` stands for, with what it implies put into
/// the `method_KEY` settings `extra` (`se_gsm` and `gnt`: `method_step1`; the methods between
/// minima: [`BETWEEN_KEY`]). Other names are returned as they are, for the registry to judge.
pub fn resolve(given: &str, extra: &mut BTreeMap<String, String>) -> MoptResult<String> {
    if given.starts_with("python:") {
        return Ok(given.to_string());
    }
    let p = plain(given);
    let single = match p.as_str() {
        "afir" | "afir_ts" => return Ok(super::afir::AfirTs::NAME.to_string()),
        "se_gsm" | "segsm" => Some("se_gsm"),
        "gnt" => Some("gnt"),
        _ => None,
    };
    if let Some(step1) = single {
        if let Some(old) = extra.get("step1") {
            if plain(old) != step1 {
                return Err(MoptError::parse(format!(
                    "method={given} follows every pair of atoms by {step1}; method_step1={old} \
                     names another way (method_step1 is the older form of method=se_gsm and \
                     method=gnt)"
                )));
            }
        }
        extra.insert("step1".to_string(), step1.to_string());
        return Ok(super::afir::AfirTs::NAME.to_string());
    }
    if let Some(name) = between_minima(&p) {
        extra.insert(BETWEEN_KEY.to_string(), name.to_string());
        return Ok(super::pairs::MinimaPairs::NAME.to_string());
    }
    Ok(p)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_names_resolve_to_methods_of_the_registry() {
        let mut extra = BTreeMap::new();
        assert_eq!(resolve("AFIR", &mut extra).unwrap(), "afir_ts");
        assert!(extra.is_empty());
        assert_eq!(resolve("se-gsm", &mut extra).unwrap(), "afir_ts");
        assert_eq!(extra.get("step1").map(String::as_str), Some("se_gsm"));
        let mut extra = BTreeMap::new();
        assert_eq!(resolve("DS-AFIR", &mut extra).unwrap(), "pairs");
        assert_eq!(extra.get(BETWEEN_KEY).map(String::as_str), Some("ds_afir"));
        let mut extra = BTreeMap::new();
        assert_eq!(resolve("geodesic", &mut extra).unwrap(), "pairs");
        assert_eq!(resolve("addf", &mut BTreeMap::new()).unwrap(), "addf");
        assert_eq!(
            resolve("python:my.module:Class", &mut BTreeMap::new()).unwrap(),
            "python:my.module:Class"
        );
        // The older form agrees, or the two are refused together.
        let mut extra = BTreeMap::from([("step1".to_string(), "gnt".to_string())]);
        assert_eq!(resolve("gnt", &mut extra).unwrap(), "afir_ts");
        let mut extra = BTreeMap::from([("step1".to_string(), "gnt".to_string())]);
        assert!(resolve("se_gsm", &mut extra).is_err());
        assert!(choices().contains("ds_afir, gsm, fsm, ieip, idpp, geodesic"));
    }
}
