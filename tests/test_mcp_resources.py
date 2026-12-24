"""The resources, templates, and prompts of the MCP server of the Python package, and
``python -m mopt_rs.docs``.

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mopt_rs._core", reason="the compiled package mopt_rs is not importable")

import mopt_rs.docs
from mopt_rs.mcp import prompts, resources
from mopt_rs.mcp.paths import Sandbox, ToolError
from mopt_rs.mcp.protocol import RpcError


def test_pages_files_and_directories_are_read(tmp_path: Path) -> None:
    docs = resources.docs_dir()
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    (root / "a b.xyz").write_text("1\n\nAr 0 0 0\n", encoding="utf-8")
    (root / "sub" / "plot.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00")
    (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")
    box = Sandbox(root)
    page = resources.read(box, docs, "mopt://docs/mcp")[0]
    assert page["mimeType"] == "text/markdown" and page["text"].startswith("# ")
    text = resources.read(box, docs, resources.root_uri("a b.xyz"))[0]
    assert text["text"].endswith("Ar 0 0 0\n")
    picture = resources.read(box, docs, "mopt://root/sub/plot.png")[0]
    assert picture["mimeType"] == "image/png"
    assert base64.b64decode(picture["blob"]).startswith(b"\x89PNG")
    listing = json.loads(resources.read(box, docs, "mopt://root/")[0]["text"])["entries"]
    assert {e["path"]: e["directory"] for e in listing} == {"a b.xyz": False, "sub": True}
    for uri in (
        "mopt://docs/none",
        "mopt://docs/../mcp",
        "mopt://root/none.xyz",
        "mopt://root/../outside.txt",
        "mopt://root/%2e%2e/outside.txt",
        "mopt://root/%ff",
        "file:///etc/passwd",
    ):
        with pytest.raises((resources.ResourceNotFound, RpcError)):
            resources.read(box, docs, uri)
    with pytest.raises(resources.ResourceNotFound, match="no documentation"):
        resources.read(box, None, "mopt://docs/mcp")
    big = root / "big.txt"
    with big.open("wb") as handle:
        handle.truncate(resources.READ_LIMIT + 1)
    with pytest.raises(RpcError, match="more than"):
        resources.read(box, docs, "mopt://root/big.txt")


def test_the_lists_and_what_can_be_watched(tmp_path: Path) -> None:
    docs = resources.docs_dir()
    box = Sandbox(tmp_path)
    listed = resources.list_resources(box, docs)
    assert {r["uri"] for r in listed} == {f"mopt://docs/{n}" for n in mopt_rs.docs.names()}
    assert all(r["title"] and r["size"] > 0 for r in listed)
    assert resources.list_resources(box, None) == []
    kinds = {t["uriTemplate"] for t in resources.templates()}
    assert kinds == {"mopt://root/{+path}", "mopt://docs/{name}", "mopt://jobs/{job_id}"}
    resources.check_watch(box, docs, "mopt://docs/mcp")
    resources.check_watch(box, docs, "mopt://root/later.txt")
    for uri in ("mopt://docs/none", "mopt://root/../x", "mopt://root/%2e%2e/x"):
        with pytest.raises(ToolError):
            resources.check_watch(box, docs, uri)
    uri = "mopt://root/later.txt"
    before = resources.fingerprint(box, uri)
    (tmp_path / "later.txt").write_text("x", encoding="utf-8")
    after = resources.fingerprint(box, uri)
    assert before == "absent" and after not in ("absent", "outside", "refused")
    assert resources.fingerprint(box, "mopt://root/../x") == "refused"
    assert resources.fingerprint(box, "mopt://docs/mcp") == "page"


def test_every_prompt_names_tools_that_exist() -> None:
    values = {"structure": "a.xyz", "job_id": "job-1", "question": "Is it polar?"}
    listed = prompts.list_prompts()
    assert [p["name"] for p in listed] == [
        "answer_question",
        "optimize_structure",
        "follow_job",
    ]
    for p in listed:
        needed = {a["name"]: values[a["name"]] for a in p["arguments"] if a["required"]}
        message = prompts.get_prompt(p["name"], needed)["messages"][0]
        assert all(v in message["content"]["text"] for v in needed.values())
        with pytest.raises(RpcError, match="needs the argument"):
            prompts.get_prompt(p["name"], {})
    with pytest.raises(RpcError, match="no prompt"):
        prompts.get_prompt("other", {})


def test_the_documentation_from_the_command_line() -> None:
    def docs(*args: str) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, "-P", "-m", "mopt_rs.docs", *args]
        return subprocess.run(command, capture_output=True, text=True, encoding="utf-8")

    listed = docs()
    assert listed.returncode == 0
    assert all(f"  {name}\n" in listed.stdout for name in mopt_rs.docs.names())
    assert docs("--path").stdout.strip() == str(mopt_rs.docs.path())
    assert mopt_rs.docs.read("mcp") == mopt_rs.docs.read("mcp.md")
    missing = docs("none")
    assert missing.returncode == 2 and "no document 'none'" in missing.stderr
    with pytest.raises(FileNotFoundError):
        mopt_rs.docs.read("../docs/mcp")
