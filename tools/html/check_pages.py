"""Check the HTML pages of mopt-rs in a headless browser.

Every page is copied with ``page_check.js`` first in its ``<head>``, opened in Chrome, Chromium
or Edge without a window (``--headless``, a fresh profile in a temporary directory), and its
controls are worked in turn: every button, every option of every list, every box and slider.
The script records uncaught errors, drawing calls on a canvas with a coordinate that is not
finite, SVG attributes and visible text that say NaN or undefined. A page with any of them
fails.

    python tools/html/check_pages.py PAGE.html [PAGE.html ...] [--browser PATH]

The browser is ``--browser``, else ``MOPT_BROWSER``, else the first of chrome, chromium and
msedge found on the PATH or in their usual places. Exit status: 0 when every page is clean,
1 when one is not, 2 when no browser is found.

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import headless  # noqa: E402

HARNESS = HERE / "page_check.js"


def check_page(path: Path, browser: str, budget_ms: int = 180000, max_steps: int = 900) -> dict:
    """The record of ``page_check.js`` for the page: one run of the browser, and where the browser
    ends before every control was worked (a large page), one run for every section of the page
    (`<section id=...>`), whose records are put together."""
    whole = run_page(path, browser, budget_ms, max_steps)
    if not whole.get("incomplete"):
        return whole
    sections = re.findall(r'<section[^>]*\bid="([^"]+)"', path.read_text(encoding="utf-8"))
    if not sections:
        return whole
    merged = {
        "steps": 0,
        "calls": 0,
        "errors": [],
        "canvas": [],
        "svg": [],
        "text": [],
        "parts": [],
    }
    seen: set[str] = set()
    for sid in sections:
        part = run_page(path, browser, budget_ms, max_steps, f"#{sid}")
        merged["steps"] += part.get("steps", 0)
        merged["calls"] += part.get("calls", 0)
        merged["parts"].append(
            f"#{sid}: {part.get('steps', 0)}" + (" (incomplete)" if part.get("incomplete") else "")
        )
        merged["incomplete"] = merged.get("incomplete", False) or bool(part.get("incomplete"))
        for kind in ("errors", "canvas", "svg", "text"):
            for item in part.get(kind, []):
                key = kind + json.dumps(
                    {k: v for k, v in item.items() if k not in ("step", "times")}, sort_keys=True
                )
                if key not in seen:
                    seen.add(key)
                    merged[kind].append(item)
    return merged


def run_page(
    path: Path, browser: str, budget_ms: int, max_steps: int, scope: str | None = None
) -> dict:
    """One run of the page in the browser (the controls of `scope`, a CSS selector, alone when it
    is given)."""
    script = (
        f"<script>window.MOPT_CHECK_MAX_STEPS = {max_steps};"
        f"window.MOPT_CHECK_SCOPE = {json.dumps(scope)};</script>"
        f"<script>{HARNESS.read_text(encoding='utf-8')}</script>"
    )
    record, done = headless.run(path, script, browser, budget_ms / 1000)
    if record is None:
        return {"errors": [{"step": "browser", "message": "the page did not load"}]}
    if not done:
        # A large page: what was found up to then counts, and the report says how far it got.
        record["incomplete"] = True
    return record


def problems(record: dict) -> int:
    return sum(len(record.get(k, [])) for k in ("errors", "canvas", "svg", "text"))


def report(path: Path, record: dict) -> str:
    lines = [
        f"{path}: {problems(record)} problem(s); {record.get('steps', 0)} actions, "
        f"{record.get('calls', 0)} drawing calls"
        + (
            " (incomplete: the browser ended first; --max-steps sets fewer)"
            if record.get("incomplete")
            else ""
        )
    ]
    if record.get("parts"):
        lines.append("  checked in parts: " + ", ".join(record["parts"]))
    for kind in ("errors", "canvas", "svg", "text"):
        for item in record.get(kind, [])[:25]:
            lines.append(f"  {kind}: " + "; ".join(f"{k}={v}" for k, v in item.items()))
        more = len(record.get(kind, [])) - 25
        if more > 0:
            lines.append(f"  {kind}: ... {more} more")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="+", type=Path)
    parser.add_argument("--browser")
    parser.add_argument("--budget-ms", type=int, default=180000)
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--json", type=Path, help="write the records of all pages to this file")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    browser = headless.find_browser(args.browser)
    if not browser:
        print("check_pages: no browser found (give --browser or MOPT_BROWSER)", file=sys.stderr)
        return 2
    records, bad = {}, 0
    for page in args.pages:
        record = check_page(page, browser, args.budget_ms, args.max_steps)
        records[str(page)] = record
        bad += problems(record) > 0
        print(report(page, record), flush=True)
    if args.json:
        args.json.write_text(json.dumps(records, indent=1), encoding="utf-8")
    print(f"check_pages: {len(args.pages) - bad} of {len(args.pages)} page(s) clean ({browser})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
