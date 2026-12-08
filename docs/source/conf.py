"""Sphinx configuration of the documentation of mopt-rs.

The documents are the Markdown files of this directory (read with MyST); ``index.rst`` holds
the table of contents. Build with::

    python -m pip install -r docs/requirements.txt
    python -m sphinx -b html docs/source docs/build/html

Read the Docs builds the same from ``.readthedocs.yaml``. The package is not imported, so a
build needs neither the Rust toolchain nor the compiled extension.

The reference of the Python interface is made by ``sphinx-autoapi``, which reads the sources
of ``python/mopt_rs`` (the ``.py`` files and the stub ``_core.pyi`` of the compiled module)
without importing them. The reference of the Rust library is rustdoc's: where
``docs/build/rustdoc/rust`` exists (``cargo doc --no-deps -p mopt-rs``, copied there by the
workflows), it is published under ``rust/`` of the site; ``api.md`` links to both.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
with (_ROOT / "pyproject.toml").open("rb") as _file:
    _PROJECT = tomllib.load(_file)["project"]

project = "mopt-rs"
author = "ss0832"
copyright = "2023-2026, ss0832"  # noqa: A001 (the name Sphinx reads)
release = str(_PROJECT["version"])
version = release

extensions = ["myst_parser", "autoapi.extension"]

# The Python interface, read from its sources (nothing is imported).
autoapi_type = "python"
autoapi_dirs = [str(_ROOT / "python" / "mopt_rs")]
autoapi_root = "autoapi"
autoapi_file_patterns = ["*.py", "*.pyi"]
# The copies of these documents and the tables of the MCP server are data, not interface.
autoapi_ignore = ["*/mopt_rs/docs/*", "*/mopt_rs/mcp/commands.json"]
# "imported-members": the names that ``mopt_rs`` takes from the compiled module ``_core``
# (``Optimizer``, ``StepMethod``, ...) are documented where a user finds them.
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
    "imported-members",
]
autoapi_member_order = "bysource"
autoapi_python_class_content = "both"
autoapi_keep_files = False
# The docstrings are plain text with Markdown-like code spans; what docutils makes of an
# odd indentation or a stray asterisk in them is no error of the documentation.
suppress_warnings = ["autoapi", "docutils"]

# The Rust interface: rustdoc's pages under rust/ of the site, where they were built.
_RUSTDOC = _ROOT / "docs" / "build" / "rustdoc"
html_extra_path = [str(_RUSTDOC)] if (_RUSTDOC / "rust").is_dir() else []
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
exclude_patterns: list[str] = []

# Headings down to the third level get anchors, so that links between the documents
# (``running.md#...``) resolve.
myst_heading_anchors = 3

html_theme = "sphinx_rtd_theme"
html_title = f"mopt-rs {release}"
