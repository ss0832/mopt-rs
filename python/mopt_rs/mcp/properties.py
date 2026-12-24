"""The tool ``find_property``: from a question about chemistry to the tool calls that answer it
(as ``crates/mopt-rs/src/mcp/properties.rs``).

The recipes are data: ``properties.json`` next to this file, the same bytes as the table of the Rust
server. A recipe holds the calls in their order with their arguments, the files with the answer, how
to read it, and what to be careful about. A question finds its recipes by the words it contains; the
client (a language model) does the rest, so that a question that finds nothing gets the list of all
properties to choose from.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

from mopt_rs.mcp.paths import Sandbox, ToolError
from mopt_rs.mcp.tables import Command

#: The most recipes that a question gets.
MOST = 3
#: The longest question (characters).
LONGEST_QUESTION = 4000
#: The texts that replace a placeholder of the recipes.
_TEXTS = ("structure", "second_structure", "smiles", "calculator")
#: The structure that step 0 builds from a SMILES.
BUILT = "{step0:molecule.xyz}"
HOW = (
    "Call the tools of the steps in their order with the arguments given. A command tool answers "
    "with a job_id: follow it with job_wait, then read the files under read with job_result and "
    "resources/read. {stepN:PATTERN} stands for the path of that file of the job of step N, "
    "and any other {name} for what missing names. Tell the user the numbers with their units, "
    "the calculator, and the notes that matter for the question."
)


@functools.lru_cache(maxsize=1)
def table() -> dict[str, Any]:
    """The table of the recipes."""
    path = Path(__file__).resolve().parent / "properties.json"
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _holds(question: str, word: str) -> bool:
    """Whether ``question`` contains ``word``: an English word as a word of its own (also with an
    s behind it), any other text anywhere."""
    if not word.isascii():
        return word in question
    start = question.find(word)
    while start >= 0:
        end = start + len(word)
        before = question[start - 1] if start else " "
        after = question[end : end + 2]
        if after.startswith("s"):
            after = after[1:]
        if not _of_word(before) and not _of_word(after[:1]):
            return True
        start = question.find(word, start + 1)
    return False


def _of_word(c: str) -> bool:
    return c.isascii() and c.isalnum()


def matching(question: str) -> list[dict[str, Any]]:
    """The recipes whose words ``question`` contains, those with the most of it first."""
    text = question.lower()
    found = []
    for k, recipe in enumerate(table()["properties"]):
        score = sum(
            len(w) if w.isascii() else 3 * len(w) for w in recipe["words"] if _holds(text, w)
        )
        if score:
            found.append((-score, k, recipe))
    return [recipe for _, _, recipe in sorted(found, key=lambda x: x[:2])]


def _filled(value: Any, texts: dict[str, str]) -> Any:
    if isinstance(value, str):
        for name, text in texts.items():
            if value == f"{{{name}}}":
                return text
        return value
    if isinstance(value, list):
        return [_filled(v, texts) for v in value]
    if isinstance(value, dict):
        return {k: _filled(v, texts) for k, v in value.items()}
    return value


def _recipe(
    recipe: dict[str, Any], texts: dict[str, str], state: dict[str, int], commands: list[Command]
) -> dict[str, Any]:
    numbered = list(enumerate(recipe["steps"], 1))
    if "structure" in recipe["needs"] and "structure" not in texts and "smiles" in texts:
        # The structure is built first (step 0).
        build = next(r for r in table()["properties"] if r["id"] == "structure")["steps"][0]
        texts = {**texts, "structure": BUILT}
        numbered.insert(0, (0, build))
    steps = []
    for number, step in numbered:
        arguments = _filled(step["arguments"], texts)
        command = next((c for c in commands if c["name"] == step["tool"]), None)
        keys = {o["key"] for o in command["options"]} if command else {"charge", "multiplicity"}
        for (name, value), option in zip(
            state.items(), ("electronic_charge", "spin_multiplicity"), strict=True
        ):
            key = option if command else name
            if value is not None and key in keys and key not in arguments:
                arguments[key] = value
        steps.append(
            {"step": number, "tool": step["tool"], "arguments": arguments, "read": step["read"]}
        )
    return {
        "property": recipe["id"],
        "title": recipe["title"],
        "steps": steps,
        "answer": recipe["answer"],
        "notes": recipe["notes"],
        "missing": [n for n in recipe["needs"] if n not in texts],
    }


def _whole(args: dict[str, Any], key: str) -> Any:
    value = args.get(key)
    if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
        raise ToolError(f"{key} is a whole number")
    return value


def find_property(
    sandbox: Sandbox, commands: list[Command], args: dict[str, Any]
) -> dict[str, Any]:
    """The answer of the tool (module text)."""
    recipes = table()["properties"]
    texts: dict[str, str] = {}
    for key in (*_TEXTS, "question", "property"):
        value = args.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise ToolError(f"{key} is a string")
        if key in _TEXTS:
            texts[key] = value
    for key in ("structure", "second_structure"):
        if key in texts:
            sandbox.existing(texts[key])
    texts.setdefault("calculator", table()["default_calculator"])
    state = {k: _whole(args, k) for k in ("charge", "multiplicity")}
    question, name = args.get("question"), args.get("property")
    if name is not None:
        chosen = [r for r in recipes if r["id"] == name]
        if not chosen:
            raise ToolError(f"no property '{name}' (known: {', '.join(r['id'] for r in recipes)})")
    elif question is not None:
        if len(question) > LONGEST_QUESTION:
            raise ToolError(f"question has more than {LONGEST_QUESTION} characters")
        chosen = matching(question)[:MOST]
    else:
        chosen = []
    out: dict[str, Any] = {
        "recipes": [_recipe(r, texts, state, commands) for r in chosen],
        "other_properties": [
            {"property": r["id"], "title": r["title"]} for r in recipes if r not in chosen
        ],
    }
    if chosen:
        out["how"] = HOW
    else:
        out["how"] = (
            "Choose the property that the question is about from other_properties and call "
            "find_property with property."
        )
    return out
