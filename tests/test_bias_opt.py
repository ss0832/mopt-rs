"""``run_biasopt`` from Python (:mod:`mopt_rs.bias_opt`): the numbers are those of the files, and the
derivatives those of central differences.

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("mopt_rs._core", reason="the compiled package mopt_rs is not importable")

from mopt_rs import bias_opt

EXAMPLE = Path(__file__).parent.parent / "examples" / "quickstart" / "biasopt_lj7"


def _settings(folder: Path, **values: float) -> Path:
    """The example in ``folder`` with other start values of its parameters."""
    if not folder.exists():
        shutil.copytree(EXAMPLE, folder)
    doc = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    for name, value in values.items():
        doc["parameters"][name]["value"] = value
    path = folder / "changed.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_the_quantities_and_their_derivatives(tmp_path: Path) -> None:
    folder = tmp_path / "lj7"
    names = json.loads((EXAMPLE / "settings.json").read_text(encoding="utf-8"))["parameters"]
    start = {k: float(v["value"]) for k, v in names.items()}
    r = bias_opt.run(_settings(folder), stage="evaluate", output_dir=tmp_path / "a")
    assert r.exit_code == 0 and r.directory == tmp_path / "a"
    assert r.quantities and set(r.gradients) == set(r.quantities)
    name = next(iter(start))
    h = 0.02 * max(1.0, abs(start[name]))
    ends = []
    for k, sign in enumerate((1.0, -1.0)):
        path = _settings(folder, **{name: start[name] + sign * h})
        ends.append(bias_opt.run(path, stage="evaluate", output_dir=tmp_path / f"b{k}"))
    checked = 0
    for quantity, by in r.gradients.items():
        numeric = (ends[0].quantities[quantity] - ends[1].quantities[quantity]) / (2.0 * h)
        if abs(numeric) > 1e-3:
            assert by[name] == pytest.approx(numeric, rel=0.03), quantity
            checked += 1
    assert checked > 0
    with pytest.raises(ValueError, match="one of all, evaluate"):
        bias_opt.run(folder / "changed.json", stage="guess")
    assert bias_opt.run(tmp_path / "none.json", output_dir=tmp_path / "c").exit_code != 0


def test_the_tables_of_the_species_and_of_the_ranking(tmp_path: Path) -> None:
    table = tmp_path / "species_parameters.csv"
    table.write_text("species,level,potential\nPMe3,0.11,0.04\nPF3,0.01,0.05\n", encoding="utf-8")
    expected = {
        "PMe3": {"level": 0.11, "potential": 0.04},
        "PF3": {"level": 0.01, "potential": 0.05},
    }
    assert bias_opt.species(table) == expected
    assert bias_opt.species(tmp_path) == expected
    assert bias_opt.species(tmp_path / "none.csv") == {}
    assert bias_opt.ranking(tmp_path) == []
    ranking = tmp_path / "species_ranking.csv"
    ranking.write_text("rank,species,distance\n1,PF3,0.2\n2,PMe3,1.4\n", encoding="utf-8")
    assert bias_opt.ranking(tmp_path) == [("PF3", 0.2), ("PMe3", 1.4)]
    # By the objective; the last species has no rank (left out for its expected error).
    ranking.write_text("rank,species,objective\n1,PMe3,3.5\n2,PF3,4.0\n,PH3,\n", encoding="utf-8")
    assert bias_opt.ranking(tmp_path) == [("PMe3", 3.5), ("PF3", 4.0)]
