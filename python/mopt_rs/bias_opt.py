"""The constants of bias potentials as parameters of a model (the command ``run_biasopt``).

:func:`run` runs the command on a settings file and reads what it wrote; :func:`species` and
:func:`ranking` read the table of the species and the ranking of a run. The stages
(``learn``, ``optimize``, ``match``, ``evaluate``) each run on their own; see the page
"Optimization of the constants of bias potentials" of the documentation for the settings.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from mopt_rs import _core

__all__ = ["BiasoptResult", "STAGES", "ranking", "run", "species"]

STAGES = ("all", "evaluate", "learn", "optimize", "match")


@dataclass(frozen=True)
class BiasoptResult:
    """What a run of ``run_biasopt`` left in its output directory."""

    directory: Path
    exit_code: int
    parameters: dict[str, float] = field(default_factory=dict)
    """The optimized parameters (``biasopt_parameters.csv``; the fixed ones included)."""
    quantities: dict[str, float] = field(default_factory=dict)
    """The quantities of the model at those parameters."""
    gradients: dict[str, dict[str, float]] = field(default_factory=dict)
    """``gradients[quantity][parameter]``: the derivative in every free parameter."""
    history: list[dict[str, str]] = field(default_factory=list)
    """The accepted points of the optimization (``biasopt_history.csv``)."""
    species: dict[str, dict[str, float]] = field(default_factory=dict)
    """The parameters of the species (``species_parameters.csv``)."""
    ranking: list[tuple[str, float]] = field(default_factory=list)
    """The species by their distance, nearest first (``species_ranking.csv``)."""


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def species(path: str | Path) -> dict[str, dict[str, float]]:
    """The table of the species at ``path`` (a file, or a run directory with
    ``species_parameters.csv``): ``{species: {parameter: value}}``."""
    path = Path(path)
    if path.is_dir():
        path = path / "species_parameters.csv"
    out: dict[str, dict[str, float]] = {}
    for row in _rows(path):
        name = row.pop("species")
        out[name] = {k: float(v) for k, v in row.items()}
    return out


def ranking(directory: str | Path) -> list[tuple[str, float]]:
    """The species of ``species_ranking.csv`` in ``directory`` with their distances (or with the
    objective, for ``"by": "objective"``), the best first. A species without a rank (no value of the
    objective, or left out for its expected error) is not among them."""
    rows = [row for row in _rows(Path(directory) / "species_ranking.csv") if row.get("rank", "1")]
    return [
        (row["species"], float(row["distance"] if "distance" in row else row["objective"]))
        for row in rows
    ]


def run(
    settings: str | Path,
    stage: str = "all",
    output_dir: str | Path = "biasopt_result",
) -> BiasoptResult:
    """Run ``run_biasopt SETTINGS --stage STAGE -o OUTPUT_DIR`` and read its results.

    ``stage`` is ``all`` (the stages the settings have sections for), ``evaluate``,
    ``learn``, ``optimize``, or ``match``. The exit code is in the result; the messages of
    the run are in ``mopt.log`` of the output directory.
    """
    if stage not in STAGES:
        raise ValueError(f"stage {stage!r}: one of {', '.join(STAGES)}")
    directory = Path(output_dir)
    code = int(
        _core.run_cli("run_biasopt", [str(settings), "--stage", stage, "-o", str(directory)])
    )
    parameters = {
        row["parameter"]: float(row["value"]) for row in _rows(directory / "biasopt_parameters.csv")
    }
    quantities: dict[str, float] = {}
    gradients: dict[str, dict[str, float]] = {}
    for row in _rows(directory / "biasopt_quantities.csv"):
        name = row["quantity"]
        quantities[name] = float(row["value"])
        gradients[name] = {
            key[len("d/d ") :]: float(value) for key, value in row.items() if key.startswith("d/d ")
        }
    return BiasoptResult(
        directory=directory,
        exit_code=code,
        parameters=parameters,
        quantities=quantities,
        gradients=gradients,
        history=_rows(directory / "biasopt_history.csv"),
        species=species(directory) if (directory / "species_parameters.csv").is_file() else {},
        ranking=ranking(directory),
    )
