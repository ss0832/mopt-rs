//! What the stage `match` of `run_biasopt` recommends, as a part of the page
//! `biasopt_report.html`: the species of a table (built into mopt-rs, given by the user, or learned
//! in the run) in their order, as a figure and as a table with their parameters.
//!
//! The page of the stage `optimize` has a place for it ([`PLACE`]), so that the way of the
//! parameters and the species they lead to stand on one page, whether the stages run together or
//! one after the other. Without such a page one is made with the ranking alone.
//!
//! MultiOptPy: no counterpart (new in mopt-rs 2.6.0).
//!
//! This file is part of mopt-rs.
//! Copyright (C) 2023-2026 ss0832
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::fmt::Write as _;
use std::path::Path;

use super::autots_report::{escape, STYLE};
use crate::error::MoptResult;

/// The place of the ranking on the page, empty until there is one.
pub(super) const PLACE: (&str, &str) = ("<!--ranking-->", "<!--/ranking-->");

/// A species of the ranking.
pub(super) struct Entry {
    pub species: String,
    /// The objective or the distance; infinite where there is none.
    pub value: f64,
    /// The error to be expected.
    pub error: Option<f64>,
    /// Whether it has a rank (or was left out, for the reason of `remark`).
    pub ranked: bool,
    pub remark: String,
    /// Its parameters, in the order of [`Ranking::columns`].
    pub parameters: Vec<f64>,
}

/// The ranking, the best species first.
pub(super) struct Ranking<'a> {
    /// The heading of a page of its own.
    pub heading: String,
    /// Where the parameters of the species are from.
    pub table: String,
    /// What the species are ranked by: an expression, or the kind of the distance.
    pub by: String,
    /// Whether `by` is the objective of the model.
    pub objective: bool,
    pub columns: &'a [String],
    /// The parameters the distances are measured from.
    pub point: Option<Vec<f64>>,
    pub entries: Vec<Entry>,
}

/// A number with as many digits as a reader needs.
fn short(v: f64) -> String {
    if v == 0.0 {
        "0".to_string()
    } else if v.abs() >= 1e5 || v.abs() < 1e-3 {
        format!("{v:.2e}")
    } else {
        let digits = (3 - v.abs().log10().floor() as i32).clamp(0, 5) as usize;
        format!("{v:.digits$}")
    }
}

/// The label `v` of an axis with the steps `by`: as many decimals as the steps have.
fn tick(v: f64, by: f64) -> String {
    if v != 0.0 && (v.abs() >= 1e5 || by < 1e-4) {
        return format!("{v:.1e}");
    }
    let decimals = (-(by * 1.0001).log10().floor()).clamp(0.0, 5.0) as usize;
    format!("{v:.decimals$}")
}

/// Round steps (1, 2, 5 times a power of ten) that cut `range` into about five parts.
fn step(range: f64) -> f64 {
    let raw = range / 5.0;
    let power = 10f64.powf(raw.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|m| m * power)
        .find(|s| *s >= raw)
        .unwrap_or(raw)
}

impl Ranking<'_> {
    /// Every species as a point on one axis, with its expected error as a bar.
    fn figure(&self) -> String {
        const ROW: f64 = 26.0;
        const LEFT: f64 = 150.0;
        const RIGHT: f64 = 660.0;
        let shown: Vec<&Entry> = self
            .entries
            .iter()
            .filter(|e| e.value.is_finite())
            .collect();
        if shown.is_empty() {
            return String::new();
        }
        // The axis covers all values and the bars of the species with a rank; a distance starts
        // at zero.
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for e in &shown {
            let bar = if e.ranked {
                e.error.unwrap_or(0.0)
            } else {
                0.0
            };
            low = low.min(e.value - bar);
            high = high.max(e.value + bar);
        }
        if !self.objective {
            low = 0.0;
        }
        if high - low < 1e-12 * high.abs().max(1.0) {
            (low, high) = (low - 0.5, high + 0.5);
        }
        let by = step(high - low);
        let (low, high) = ((low / by).floor() * by, (high / by).ceil() * by);
        let x = |v: f64| LEFT + (v.clamp(low, high) - low) / (high - low) * (RIGHT - LEFT);
        let bottom = 12.0 + ROW * shown.len() as f64;
        let mut svg = format!(
            "<div class=\"chart\"><svg viewBox=\"0 0 760 {:.0}\" role=\"img\" \
             aria-label=\"The species in their order\" font-size=\"13\">",
            bottom + 44.0
        );
        let ticks = ((high - low) / by).round() as usize;
        for k in 0..=ticks {
            let v = low + by * k as f64;
            let at = x(v);
            let _ = write!(
                svg,
                "<line x1=\"{at:.1}\" x2=\"{at:.1}\" y1=\"8\" y2=\"{bottom:.1}\" \
                 stroke=\"var(--line)\"/><text x=\"{at:.1}\" y=\"{:.1}\" text-anchor=\"middle\" \
                 fill=\"var(--muted)\">{}</text>",
                bottom + 17.0,
                tick(if v.abs() < by * 1e-9 { 0.0 } else { v }, by)
            );
        }
        for (i, e) in shown.iter().enumerate() {
            let y = 12.0 + ROW * (i as f64 + 0.5);
            let ink = if e.ranked {
                "var(--s-blue)"
            } else {
                "var(--muted)"
            };
            let error = e
                .error
                .map_or_else(String::new, |v| format!(" \u{b1} {}", short(v)));
            let _ = write!(
                svg,
                "<g><title>{}: {}{error}{}</title><text x=\"{:.1}\" y=\"{:.1}\" \
                 text-anchor=\"end\" fill=\"{}\">{}</text>",
                escape(&e.species),
                short(e.value),
                if e.remark.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", escape(&e.remark))
                },
                LEFT - 14.0,
                y + 4.5,
                if e.ranked {
                    "var(--fg)"
                } else {
                    "var(--muted)"
                },
                escape(&e.species),
            );
            if let Some(v) = e.error {
                let _ = write!(
                    svg,
                    "<line x1=\"{:.1}\" x2=\"{:.1}\" y1=\"{y:.1}\" y2=\"{y:.1}\" stroke=\"{ink}\" \
                     stroke-width=\"2\" opacity=\".45\"/>",
                    x(e.value - v),
                    x(e.value + v)
                );
            }
            let _ = write!(
                svg,
                "<circle cx=\"{:.1}\" cy=\"{y:.1}\" r=\"5\" fill=\"{}\" stroke=\"{ink}\" \
                 stroke-width=\"2\"/><text x=\"{:.1}\" y=\"{:.1}\" fill=\"var(--muted)\">{}</text></g>",
                x(e.value),
                if e.ranked { ink } else { "none" },
                RIGHT + 12.0,
                y + 4.5,
                short(e.value)
            );
        }
        let _ = write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"var(--fg)\">{}</text>\
             </svg></div>",
            0.5 * (LEFT + RIGHT),
            bottom + 38.0,
            escape(&self.by)
        );
        svg
    }

    /// The part of the page.
    pub(super) fn section(&self) -> String {
        let mut out = String::from(
            "<section class=\"card glass\" id=\"ranking\"><h2>Recommended species</h2>",
        );
        let what = if self.objective {
            format!(
                "The objective <code>{}</code> of the model with the parameters of every species, \
                 every stationary point optimized again; the lowest comes first.",
                escape(&self.by)
            )
        } else {
            format!(
                "The {} of the parameters of every species from those of the last row of the \
                 table; the nearest comes first.",
                escape(&self.by)
            )
        };
        let _ = write!(
            out,
            "<p>{what} Parameters of the species: {}.</p>",
            escape(&self.table)
        );
        if let Some(best) = self.entries.iter().find(|e| e.ranked) {
            let _ = write!(
                out,
                "<p><strong>First: {}</strong>, {}{}</p>",
                escape(&best.species),
                short(best.value),
                best.error.map_or_else(String::new, |e| format!(
                    " with an expected error of {}",
                    short(e)
                ))
            );
        }
        out.push_str(&self.figure());
        let errors = self.entries.iter().any(|e| e.error.is_some());
        let remarks = self.entries.iter().any(|e| !e.remark.is_empty());
        out.push_str("<div class=\"table-wrap\"><table><thead><tr><th>rank</th><th>species</th>");
        out.push_str(if self.objective {
            "<th>objective</th>"
        } else {
            "<th>distance</th>"
        });
        if errors {
            out.push_str("<th>expected error</th>");
        }
        for c in self.columns {
            let _ = write!(out, "<th>{}</th>", escape(c));
        }
        if remarks {
            out.push_str("<th>remark</th>");
        }
        out.push_str("</tr></thead><tbody>");
        for (i, e) in self.entries.iter().enumerate() {
            let _ = write!(
                out,
                "<tr><td>{}</td><td>{}</td><td>{}</td>",
                if e.ranked {
                    (i + 1).to_string()
                } else {
                    "\u{2013}".to_string()
                },
                escape(&e.species),
                if e.value.is_finite() {
                    short(e.value)
                } else {
                    "none".to_string()
                }
            );
            if errors {
                let _ = write!(out, "<td>{}</td>", e.error.map_or_else(String::new, short));
            }
            for v in &e.parameters {
                let _ = write!(out, "<td>{}</td>", short(*v));
            }
            if remarks {
                let _ = write!(out, "<td>{}</td>", escape(&e.remark));
            }
            out.push_str("</tr>");
        }
        if let Some(point) = &self.point {
            let _ = write!(out, "<tr><td></td><td><em>the point</em></td><td>0</td>");
            if errors {
                out.push_str("<td></td>");
            }
            for v in point {
                let _ = write!(out, "<td>{}</td>", short(*v));
            }
            if remarks {
                out.push_str("<td></td>");
            }
            out.push_str("</tr>");
        }
        out.push_str("</tbody></table></div>");
        if errors || self.entries.iter().any(|e| !e.ranked) {
            out.push_str(
                "<p class=\"note\">The bar of a point is its expected error (one that reaches the \
                 end of the axis goes on); an open point is a species without a rank, for the \
                 reason in the table.</p>",
            );
        }
        out.push_str("</section>");
        out
    }

    /// Put the ranking into the page `file` (in the place of an earlier one), or write a page with
    /// it alone.
    pub(super) fn write(&self, file: &Path) -> MoptResult<()> {
        let section = self.section();
        let page = std::fs::read_to_string(file)
            .ok()
            .and_then(|old| {
                let start = old.find(PLACE.0)? + PLACE.0.len();
                let end = start + old.get(start..)?.find(PLACE.1)?;
                Some(format!("{}{section}{}", old.get(..start)?, old.get(end..)?))
            })
            .unwrap_or_else(|| {
                format!(
                    "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
                     <meta http-equiv=\"Content-Security-Policy\" \
                     content=\"default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; \
                     style-src 'unsafe-inline'; img-src data: blob:; font-src data:; \
                     base-uri 'none'; form-action 'none'\">\n\
                     <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
                     <title>{}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n\
                     <main>\n<div class=\"hero\"><h1>{}</h1>\n\
                     <p>mopt-rs {} \u{b7} {} species</p></div>\n{}{section}{}\n</main>\n</body>\n\
                     </html>\n",
                    escape(&self.heading),
                    escape(&self.heading),
                    crate::VERSION,
                    self.entries.len(),
                    PLACE.0,
                    PLACE.1
                )
            });
        std::fs::write(file, page)?;
        Ok(())
    }
}
