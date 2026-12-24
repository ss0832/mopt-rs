"""``CITATION.cff`` and the version of the package agree.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _one(pattern: str, name: str) -> str:
    found = re.findall(pattern, (ROOT / name).read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert len(found) == 1, (name, pattern, found)
    return str(found[0])


def test_the_versions_agree() -> None:
    version = _one(r'^version = "([^"]+)"$', "Cargo.toml")
    assert _one(r'^version: "([^"]+)"$', "CITATION.cff") == version
    assert _one(r'^version = "([^"]+)"$', "pyproject.toml") == version
    # The crates of the workspace ask for each other by the same version.
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    own = re.findall(r'^mopt-[a-z]+ = \{ path = "[^"]+", version = "([^"]+)" \}$', text, re.M)
    assert own == [version] * 3


def test_the_doi_of_all_versions_is_the_one_to_cite() -> None:
    doi = _one(r'^doi: "([^"]+)"$', "CITATION.cff")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert doi.startswith("10.5281/zenodo.") and doi in readme
