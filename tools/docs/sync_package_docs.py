"""Copy the documentation and the licences into the packages, so that each holds what it needs.

The Markdown sources live in ``docs/source``. A wheel holds only what is inside the Python
package, and a crate of a registry only what is inside the crate, so every ``*.md`` there is
copied to ``python/mopt_rs/docs/`` (``mopt_rs.docs`` finds it: ``python -m mopt_rs.docs``) and
to ``crates/mopt-rs/docs/`` (the ``mopt`` binary embeds it). ``LICENSE`` and the notices of
``third_party`` go into the crates that are published (:data:`COPIES`). Run after a change of the
documentation::

    python -I tools/docs/sync_package_docs.py <repository root> [--check]

``--check`` writes nothing and exits with 1 when a copy is missing, differs from its source,
or has no source any more (``tests/test_package_docs.py`` does the same).

``CHANGELOG.md`` at the top of the repository is the source of the page ``changelog``: it is
copied to ``docs/source/changelog.md`` first (and from there into the package, as every page).

This file is part of mopt-py (the Python interface of mopt-rs).
This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Files outside docs/source that are pages of the documentation: (source, name of the page).
TOP_LEVEL_PAGES = (("CHANGELOG.md", "changelog.md"),)


# What is copied: (files of the repository, directory of the copies). A directory of copies holds
# nothing else that matches the pattern, except where the pattern is the name of one file.
COPIES = (
    ("docs/source/*.md", "python/mopt_rs/docs"),
    ("docs/source/*.md", "crates/mopt-rs/docs"),
    ("third_party/*", "crates/mopt-rs/third_party"),
    ("LICENSE", "crates/mopt-rs"),
    ("LICENSE", "crates/mopt-chem"),
    ("third_party/CHEMISTRY_LAYER.md", "crates/mopt-chem/third_party"),
    ("third_party/CHEMATIC_MIT_LICENSE.txt", "crates/mopt-chem/third_party"),
    ("third_party/RDKIT_BSD3_LICENSE.txt", "crates/mopt-chem/third_party"),
    ("LICENSE", "crates/mopt-descriptors"),
)


def pairs(root: Path) -> list[tuple[Path, Path]]:
    """Every file that is copied, with its copy."""
    return [
        (source, root / target / source.name)
        for pattern, target in COPIES
        for source in sorted(root.glob(pattern))
        if source.is_file()
    ]


def left_over(root: Path) -> list[Path]:
    """Copies whose source is gone."""
    wanted = {copy for _, copy in pairs(root)}
    return [
        copy
        for pattern, target in COPIES
        if "*" in pattern
        for copy in sorted((root / target).glob(pattern.rpartition("/")[2]))
        if copy.is_file() and copy not in wanted
    ]


def differences(root: Path) -> list[str]:
    """What differs between the sources and the copies (empty when they agree)."""
    source = root / "docs" / "source"
    out = []
    for origin, page in TOP_LEVEL_PAGES:
        if not (root / origin).is_file():
            out.append(f"{origin}: missing at the top of the repository")
        elif not (source / page).is_file():
            out.append(f"{page}: not in docs/source (the copy of {origin})")
        elif (source / page).read_bytes() != (root / origin).read_bytes():
            out.append(f"{page}: differs from {origin}")
    for original, copy in pairs(root):
        name = copy.relative_to(root).as_posix()
        if not copy.is_file():
            out.append(f"{name}: missing")
        elif copy.read_bytes() != original.read_bytes():
            out.append(f"{name}: differs from {original.relative_to(root).as_posix()}")
    out.extend(f"{copy.relative_to(root).as_posix()}: has no source" for copy in left_over(root))
    return out


def sync(root: Path) -> list[str]:
    """Make the copies agree with the sources; returns the names written or removed."""
    source = root / "docs" / "source"
    changed = []
    for origin, page in TOP_LEVEL_PAGES:
        if (root / origin).is_file():
            data = (root / origin).read_bytes()
            if not (source / page).is_file() or (source / page).read_bytes() != data:
                (source / page).write_bytes(data)
                changed.append(f"docs/source/{page} (from {origin})")
    for original, copy in pairs(root):
        data = original.read_bytes()
        if not copy.is_file() or copy.read_bytes() != data:
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(data)
            changed.append(copy.relative_to(root).as_posix())
    for copy in left_over(root):
        copy.unlink()
        changed.append(f"{copy.relative_to(root).as_posix()} (removed)")
    return changed


def is_repository_root(root: Path) -> bool:
    """Whether ``root`` is the top of a mopt-rs checkout (sources and package both there)."""
    return (
        (root / "Cargo.toml").is_file()
        and (root / "docs" / "source").is_dir()
        and (root / "python" / "mopt_rs" / "__init__.py").is_file()
    )


def main(argv: list[str]) -> int:
    """Exit code of the tool."""
    parser = argparse.ArgumentParser(
        prog="sync_package_docs.py",
        description="Copy the documentation and the licences into the Python package and the crates.",
    )
    parser.add_argument(
        "root", type=Path, help="the repository root (holds Cargo.toml and docs/source)"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit with 1 when a copy is missing, differs, or has no source",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not is_repository_root(root):
        print(
            f"sync_package_docs.py: {root} is not a mopt-rs repository root "
            "(expected Cargo.toml, docs/source/ and python/mopt_rs/ there)",
            file=sys.stderr,
        )
        return 2
    if args.check:
        found = differences(root)
        for line in found:
            print(line)
        return 1 if found else 0
    for name in sync(root):
        print(f"updated {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
