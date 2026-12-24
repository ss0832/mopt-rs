"""Questions about chemistry to the MCP server: every recipe is a call that the server accepts,
questions find the recipe they mean, and one question is followed to its number.

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mopt_rs._core", reason="the compiled package mopt_rs is not importable")

from mopt_rs.mcp import properties, tables
from mopt_rs.mcp.paths import Sandbox, ToolError
from mopt_rs.mcp.prompts import get_prompt

HERE = Path(__file__).resolve().parent
WATER = "3\n0 1\nO 0.0 0.0 0.117\nH 0.0 0.757 -0.469\nH 0.0 -0.757 -0.469\n"
COMMANDS = tables.load_commands()


def ask(root: Path, **args: Any) -> dict[str, Any]:
    return properties.find_property(Sandbox(root), COMMANDS, args)


def test_questions_find_their_recipe(tmp_path: Path) -> None:
    text = (HERE / "golden/mcp/questions.json").read_text(encoding="utf-8")
    wrong = []
    for question, wanted in json.loads(text):
        found = [r["property"] for r in ask(tmp_path, question=question)["recipes"]]
        if (found[0] if found else None) != wanted:
            wrong.append((question, wanted, found))
    assert not wrong


def test_every_recipe_is_a_call_that_the_server_takes() -> None:
    components = {t["name"]: t for t in tables.component_tools(COMMANDS)}
    recipes = properties.table()["properties"]
    names = [r["id"] for r in recipes]
    assert len(set(names)) == len(names) >= 25
    for recipe in recipes:
        assert recipe["words"] and all(w == w.lower() and w for w in recipe["words"])
        assert set(recipe["needs"]) >= {
            n
            for n in ("structure", "second_structure", "smiles")
            if f"{{{n}}}" in json.dumps(recipe["steps"])
        }
        for number, step in enumerate(recipe["steps"], 1):
            given = step["arguments"]
            for earlier in re.findall(r"\{step(\d+):", json.dumps(given)):
                assert int(earlier) < number
            command = next((c for c in COMMANDS if c["name"] == step["tool"]), None)
            if command is None:
                assert set(given) <= set(components[step["tool"]]["inputSchema"]["properties"])
                continue
            assert command["implemented"] and step["read"]
            known = {o["key"]: o for o in command["options"] if o["implemented"]}
            for key, value in given.items():
                if key == "INPUT":
                    assert isinstance(value, list) and value
                    continue
                assert key in known, (recipe["id"], key)
                many = known[key]["arity"] in ("zero_or_more", "one_or_more")
                assert isinstance(value, list) == many, (recipe["id"], key)
                assert (value is True) == (known[key]["arity"] == "flag"), (recipe["id"], key)


def test_what_is_put_into_a_recipe(tmp_path: Path) -> None:
    (tmp_path / "w.xyz").write_text(WATER)
    out = ask(tmp_path, property="dipole", structure="w.xyz", charge=1, multiplicity=2)
    (recipe,) = out["recipes"]
    first, second = recipe["steps"]
    assert first["arguments"] == {
        "INPUT": ["w.xyz"],
        "othersoft": "gxtb",
        "electronic_charge": 1,
        "spin_multiplicity": 2,
    }
    assert second["arguments"]["INPUT"] == ["{step1:*_optimized.xyz}"]
    assert recipe["missing"] == [] and len(out["other_properties"]) >= 24
    # From a SMILES the structure is built first.
    (recipe,) = ask(tmp_path, property="dipole", smiles="O", calculator="gfn2xtb")["recipes"]
    assert [s["step"] for s in recipe["steps"]] == [0, 1, 2]
    assert recipe["steps"][0]["arguments"]["INPUT"] == ["smiles", "O"]
    assert recipe["steps"][1]["arguments"]["INPUT"] == ["{step0:molecule.xyz}"]
    assert recipe["steps"][1]["arguments"]["othersoft"] == "gfn2xtb"
    # A recipe sets the multiplicity itself where it is about it, and the table stays as it is.
    (recipe,) = ask(tmp_path, property="spin_states", structure="w.xyz", multiplicity=5)["recipes"]
    assert [s["arguments"]["spin_multiplicity"] for s in recipe["steps"]] == [1, 3]
    (recipe,) = ask(tmp_path, property="reaction_barrier")["recipes"]
    assert recipe["missing"] == ["structure", "second_structure"]
    assert recipe["steps"][0]["arguments"]["INPUT"] == ["{structure}", "{second_structure}"]
    # The tool of a single point has its own names.
    (recipe,) = ask(tmp_path, property="energy", structure="w.xyz", charge=1)["recipes"]
    assert recipe["steps"][0]["arguments"] == {
        "structure": "w.xyz",
        "calculator": "gxtb",
        "charge": 1,
    }
    nothing = ask(tmp_path)
    assert nothing["recipes"] == [] and "Choose the property" in nothing["how"]
    for bad in (
        {"property": "taste"},
        {"question": 3},
        {"question": "x" * 4001},
        {"structure": "../w.xyz"},
        {"structure": "none.xyz"},
        {"charge": "1"},
        {"multiplicity": True},
    ):
        with pytest.raises(ToolError):
            ask(tmp_path, **bad)


def test_the_prompt_leads_to_the_recipes() -> None:
    def text(**given: str) -> str:
        message = get_prompt("answer_question", dict(given))["messages"][0]
        return str(message["content"]["text"])

    asked = text(question="Is it polar?", structure="w.xyz")
    assert "Is it polar?" in asked and "find_property" in asked and "in w.xyz" in asked
    assert "SMILES" in text(question="Is water polar?")


def test_a_question_is_followed_to_its_number(tmp_path: Path) -> None:
    """The dipole moment of water from its SMILES, as a client goes through the recipe: every
    step a job, its files the input of the next."""
    from test_mcp_features import Client

    root = tmp_path / "root"
    root.mkdir()
    client = Client(root, tmp_path)
    try:
        client.initialize()
        found = client.ok("find_property", {"question": "Dipole moment of water?", "smiles": "O"})
        recipe = found["recipes"][0]
        assert recipe["property"] == "dipole"
        directories: dict[int, Path] = {}
        for step in recipe["steps"]:

            def path(m: re.Match[str]) -> str:
                (file,) = directories[int(m[1])].rglob(m[2])
                return file.relative_to(root).as_posix()

            arguments = dict(step["arguments"])
            arguments["INPUT"] = [
                re.sub(r"\{step(\d+):([^}]*)\}", path, x) for x in arguments["INPUT"]
            ]
            job = client.ok(step["tool"], arguments)["job_id"]
            done = client.ok("job_wait", {"job_id": job, "timeout_seconds": 120})
            assert done["state"] == "finished", done
            directories[step["step"]] = root / "mcp_jobs" / job
            for read in step["read"]:
                assert list(directories[step["step"]].rglob(read["file"])), read
        (table,) = directories[2].rglob("descriptors_extended.csv")
        total = next(x for x in table.read_text().splitlines() if x.startswith("dipole,,total,"))
        # 2.21 D with g-xTB at its own geometry (the experiment: 1.855 D).
        assert float(total.split(",")[3]) == pytest.approx(2.21, abs=0.03)
        assert total.split(",")[4] == "debye"
    finally:
        client.close()
