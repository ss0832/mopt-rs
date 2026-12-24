"""Use the HTML pages of mopt-rs in a headless browser and check what they then show.

Every page is copied with ``page_facts.js`` first in its ``<head>`` and opened in Chrome, Chromium
or Edge without a window. The script lists what the page offers (sections, controls, tables,
figures) and uses it (a path between two minima, atoms chosen and moved, files saved); a check
that does not hold fails the page, and so does an entry of the stored list (``baseline/<kind>.json``)
that the page no longer has. A page may offer more than its list.

    python tools/html/check_facts.py PAGE.html [PAGE.html ...] [--browser PATH]
    python tools/html/check_facts.py --store mapper_hno_states=PAGE.html ...   store the lists

A page is compared with the list whose name is in its path (``mapper_hno_states``, ``autots_leps_ho``,
``water_editor``, ...); a page without one is checked alone. Exit status as of ``check_pages.py``.

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import headless  # noqa: E402

SCRIPT = HERE / "page_facts.js"
BASELINE = HERE / "baseline"


def facts(path: Path, browser: str, seconds: float = 240) -> dict:
    """The record of ``page_facts.js`` for the page."""
    script = f"<script>{SCRIPT.read_text(encoding='utf-8')}</script>"
    record, done = headless.run(path, script, browser, seconds)
    if record is None:
        record = {"errors": ["the page did not load"], "checks": [], "inventory": {}}
    elif not done:
        record["errors"].append(f"ended after {len(record['checks'])} checks ({seconds:.0f} s)")
    return record


def lost(old: dict, new: dict) -> list[str]:
    """The entries of the list `old` that the page no longer has."""
    return [
        f"{section}: {entry}"
        for section, entries in old.items()
        for entry in entries
        if entry not in new.get(section, [])
    ]


def baseline_of(path: Path) -> Path | None:
    """The stored list for the page: the one whose name is in its path."""
    names = sorted(BASELINE.glob("*.json"), key=lambda p: -len(p.stem))
    return next((p for p in names if p.stem in path.as_posix()), None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="+")
    parser.add_argument("--browser")
    parser.add_argument("--store", action="store_true", help="store the lists (NAME=PAGE)")
    parser.add_argument("--json", type=Path, help="write the records of all pages to this file")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    browser = headless.find_browser(args.browser)
    if not browser:
        print("check_facts: no browser found (give --browser or MOPT_BROWSER)", file=sys.stderr)
        return 2
    records, bad = {}, 0
    for text in args.pages:
        name, _, given = text.rpartition("=") if args.store else ("", "", text)
        page = Path(given)
        record = facts(page, browser)
        records[given] = record
        wrong = [f"error: {e}" for e in record["errors"]]
        wrong += [
            f"failed: {c['name']} ({json.dumps(c['found'], ensure_ascii=False)[:400]})"
            for c in record["checks"]
            if not c["ok"]
        ]
        if args.store:
            if not name:
                parser.error("--store takes NAME=PAGE")
            BASELINE.mkdir(exist_ok=True)
            out = json.dumps(record["inventory"], indent=1, sort_keys=True, ensure_ascii=False)
            (BASELINE / f"{name}.json").write_text(out + "\n", encoding="utf-8", newline="\n")
        else:
            stored = baseline_of(page)
            if stored:
                old = json.loads(stored.read_text(encoding="utf-8"))
                gone = lost(old, record["inventory"])
                wrong += [f"lost ({stored.stem}): {x}" for x in gone[:40]]
        bad += bool(wrong)
        entries = sum(len(v) for v in record["inventory"].values())
        held = sum(c["ok"] for c in record["checks"])
        print(f"{given}: {held} of {len(record['checks'])} checks hold, {entries} entries")
        for line in wrong:
            print("  " + line, flush=True)
    if args.json:
        args.json.write_text(json.dumps(records, indent=1), encoding="utf-8")
    print(f"check_facts: {len(args.pages) - bad} of {len(args.pages)} page(s) as they should be")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
