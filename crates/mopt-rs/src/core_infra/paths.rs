//! Paths in what a run writes for others to read (logs, reports, tables of settings): relative to
//! the directory of the run where they lie in it, and without the name of the user's home
//! directory, so that a file that is sent on does not carry it.
//!
//! MultiOptPy: no counterpart (new in mopt-rs).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::path::{Component, Path, PathBuf};

fn separator(b: u8) -> bool {
    b == b'/' || b == b'\\'
}

/// The number of separators at `i` (a path in JSON text has `\\` for one).
fn separators(b: &[u8], i: usize) -> usize {
    b[i.min(b.len())..]
        .iter()
        .take(2)
        .take_while(|c| separator(**c))
        .count()
}

/// The length of the home directory of a user that starts at `i`: `/home/NAME`, `/Users/NAME`,
/// `C:\Users\NAME`, `/mnt/c/Users/NAME`.
fn home_at(text: &str, i: usize) -> Option<usize> {
    let b = text.as_bytes();
    let word = |i: usize, w: &str| -> Option<usize> {
        let end = i + w.len();
        let same = b.get(i..end)?.eq_ignore_ascii_case(w.as_bytes());
        (same && separators(b, end) > 0).then(|| end + separators(b, end))
    };
    let first = separators(b, i);
    let windows = b.get(i).is_some_and(u8::is_ascii_alphabetic)
        && b.get(i + 1) == Some(&b':')
        && separators(b, i + 2) > 0;
    let name = if windows {
        word(i + 2 + separators(b, i + 2), "users")?
    } else if first > 0 {
        let j = i + first;
        if let Some(k) = word(j, "home").or_else(|| word(j, "Users")) {
            k
        } else {
            let drive = word(j, "mnt")?;
            let k = drive + 1;
            if !b.get(drive)?.is_ascii_alphabetic() || separators(b, k) == 0 {
                return None;
            }
            word(k + separators(b, k), "users")?
        }
    } else {
        return None;
    };
    // The name ends at the next separator; one at the end of the path has none, and ends at a
    // blank or at a mark that no name has.
    let stop = |c: u8| {
        matches!(
            c,
            b'"' | b'\''
                | b'<'
                | b'>'
                | b'|'
                | b'\n'
                | b'\r'
                | b':'
                | b'*'
                | b'?'
                | b','
                | b';'
                | b')'
        )
    };
    let mut end = name;
    while end < b.len() && !separator(b[end]) && !stop(b[end]) {
        end += 1;
    }
    if end >= b.len() || !separator(b[end]) {
        end = name
            + b[name..end]
                .iter()
                .take_while(|c| !c.is_ascii_whitespace())
                .count();
    }
    (end > name).then_some(end - i)
}

/// `text` with the home directory of every user as `~`.
pub fn hide_home(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let (mut i, mut from) = (0, 0);
    while i < b.len() {
        let candidate = separator(b[i]) || b.get(i + 1) == Some(&b':');
        // Inside a longer path or an address it is not the start of one.
        let starts = i == 0
            || !(b[i - 1].is_ascii_alphanumeric()
                || matches!(b[i - 1], b'_' | b'.' | b'-' | b'~')
                || separator(b[i - 1])
                || b[i - 1] >= 0x80);
        if candidate && starts {
            if let Some(n) = home_at(text, i) {
                out.push_str(&text[from..i]);
                out.push('~');
                i += n;
                from = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[from..]);
    out
}

/// The beginning of the name of the run directory of `input` (without its extension): below
/// `base/date` (`2026_12_31/molecule`), as MultiOptPy has it; beside the input where the input
/// lies in `base` itself, a directory of a workflow that made it, or is an absolute path.
pub fn run_stem(base: &Path, date: &str, input: &Path) -> PathBuf {
    let stem = input.with_extension("");
    let named = base.components().any(|c| c != Component::CurDir);
    if named && input.starts_with(base) {
        stem
    } else {
        base.join(date).join(stem)
    }
}

/// `text` with the paths below the directory `dir` relative to it (`dir` itself as `.`), and
/// [`hide_home`].
pub fn relative_to(text: &str, dir: &Path) -> String {
    let mut out = text.to_string();
    let mut forms: Vec<String> = Vec::new();
    for d in [Some(dir.to_path_buf()), std::path::absolute(dir).ok()]
        .into_iter()
        .flatten()
    {
        let d = d.display().to_string();
        let d = d.trim_end_matches(['/', '\\']).to_string();
        // A name of a few letters or `.` alone would match other text.
        if d.len() > 2 && d.contains(['/', '\\']) {
            forms.push(d.replace('\\', "\\\\"));
            forms.push(d.replace('\\', "/"));
            forms.push(d);
        }
    }
    forms.sort_by_key(|f| std::cmp::Reverse(f.len()));
    forms.dedup();
    for f in forms {
        for sep in ["\\\\", "\\", "/"] {
            out = out.replace(&format!("{f}{sep}"), "");
        }
        // The directory itself, not one whose name goes on (`run` in `run_2`).
        let mut kept = String::with_capacity(out.len());
        let mut rest = out.as_str();
        while let Some(at) = rest.find(&f) {
            let after = &rest[at + f.len()..];
            let whole = !after
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.'))
                || after.starts_with(". ")
                || after == ".";
            kept.push_str(&rest[..at]);
            kept.push_str(if whole { "." } else { &f });
            rest = after;
        }
        kept.push_str(rest);
        out = kept;
    }
    hide_home(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_of_a_workflow_lies_beside_its_input() {
        let stem = |base: &str, input: &str| {
            run_stem(Path::new(base), "2026_12_31", Path::new(input))
                .to_string_lossy()
                .replace('\\', "/")
        };
        assert_eq!(stem(".", "a.xyz"), "./2026_12_31/a");
        assert_eq!(stem(".", "eda/a.xyz"), "./2026_12_31/eda/a");
        assert_eq!(stem("./work", "eda/a.xyz"), "./work/2026_12_31/eda/a");
        assert_eq!(stem("./work", "./work/in/a_1.xyz"), "./work/in/a_1");
        assert_eq!(stem("/tmp/work", "/tmp/work/a.xyz"), "/tmp/work/a");
        assert_eq!(stem("/tmp/work", "a.xyz"), "/tmp/work/2026_12_31/a");
    }

    #[test]
    fn the_name_of_a_home_directory_is_not_written() {
        for (given, want) in [
            (
                "from /home/taro/run/a.xyz: 3 atoms",
                "from ~/run/a.xyz: 3 atoms",
            ),
            ("/Users/taro/a.xyz", "~/a.xyz"),
            (r"C:\Users\Taro Yamada\run\a.xyz", r"~\run\a.xyz"),
            ("C:/Users/taro/a", "~/a"),
            (r#"{"x":"C:\\Users\\taro\\a"}"#, r#"{"x":"~\\a"}"#),
            ("(/mnt/c/Users/taro/a)", "(~/a)"),
            ("in /home/taro and more", "in ~ and more"),
            // Not a home directory.
            (
                "https://example.org/home/page",
                "https://example.org/home/page",
            ),
            ("./home/x /homes/x a/Users/b", "./home/x /homes/x a/Users/b"),
            ("/tmp/a /opt/home/b", "/tmp/a /opt/home/b"),
            ("構造は/home/taro/aにある", "構造は/home/taro/aにある"),
            ("", ""),
        ] {
            assert_eq!(hide_home(given), want);
        }
    }

    #[test]
    fn paths_in_the_run_directory_are_relative_to_it() {
        let dir = Path::new("/data/work/run");
        assert_eq!(
            relative_to("log /data/work/run/step1/mopt.log of /data/work/run.", dir),
            "log step1/mopt.log of .."
        );
        assert_eq!(relative_to("/data/work/run_2/a", dir), "/data/work/run_2/a");
        assert_eq!(relative_to("/home/taro/x", dir), "~/x");
        // A short relative name is left alone.
        assert_eq!(relative_to("run/a", Path::new("run")), "run/a");
    }
}
