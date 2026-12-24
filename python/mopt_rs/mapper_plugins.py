"""Exploration methods and priorities of the mapper written in Python (``run_mapper -map_opt
method=python:MODULE:CLASS``): a class that gives the tasks of a minimum and, for a job, the
transition-state guesses and first paths it proposes. The mapper does the rest on the surface
of the run, as for its own methods: every path is relaxed by a chain method (``neb`` by
default; ``method_path=dmf`` and ``method_path_KEY=VALUE`` choose another and its settings),
its highest maxima join the guesses, and every guess is optimized to a transition state whose
IRC joins two minima.

The class::

    class MyMethod:
        def __init__(self, settings: dict[str, str]) -> None:
            # The method_KEY=VALUE settings of -map_opt (without "method_"), all but path*.
            ...

        def tasks(self, node: dict) -> list[dict]:
            # The tasks of a minimum, the same list in every run with the same settings (a
            # restart makes them again and skips those that were done): each with a key
            # unique among those of the node, a description, and parameters (anything JSON
            # takes), which come back in the job.
            return [{"key": f"mine:{node['id']}", "description": "...", "parameters": {}}]

        def propose(self, job: dict) -> dict:
            # What the job proposes: guesses (points) and paths (lists of points), and notes
            # for the log of the job.
            return {"guesses": [...], "paths": [[...], ...], "notes": ["..."]}

A node (and the ``start`` of a job) is a dictionary: ``id``, ``label`` (``EQ3``), ``energy``
(Hartree; an enthalpy on a variable cell), and either ``symbols``, ``positions`` (Angstrom, one
row per atom), ``charge``, ``multiplicity``, and ``cell`` (the lattice vectors in Angstrom as
rows, or ``None``), or ``variables`` (the values of an objective of plain variables) with
``names``. A job is ``id``, ``node`` (its number), ``task`` (``key``, ``description``,
``parameters``), and ``start``. A point of a proposal is the positions of the atoms (Angstrom,
rows or flat; the atoms, charge, multiplicity, and cell of the start), a dictionary with
``positions`` and ``cell`` (a structure in another cell), or the values of the variables.

A proposer computes what it needs itself (with the calculators of :mod:`mopt_rs.calculators`,
for example); the calculations of the run, their journal, and the restart are the mapper's.
The pure Rust command line refuses ``python:`` methods and priorities: they run from the commands of the
Python package (``run_mapper`` installed with ``pip install .``, the distribution
``mopt-py``, or ``mopt_rs.cli``).

Which minimum is explored next can be decided by a class as well (``run_mapper -map_opt
priority=python:MODULE:CLASS``)::

    class MyPriority:
        def __init__(self, settings: dict[str, str], temperature: float) -> None:
            # The priority_KEY=VALUE settings (without "priority_") and the temperature of the
            # run (K).
            ...

        def select(self, candidates: list[dict], state: dict) -> int | None | dict:
            # The id of the candidate to explore, or None to end the exploration; or a
            # dictionary with "node" (that id), "scores" (one number per candidate, for the
            # files of the run), and "reason" (a text for the log).
            return candidates[0]["id"]

A candidate is a node as above with ``visits`` (jobs started from it) and ``untried`` (tasks it
has left; at least one). ``state`` is ``job`` (the number of the job), ``edges`` (the
transition states: ``ts``, ``energy``, ``ends``, the ids of the two minima, and ``barriers``,
Hartree), and ``random`` (a number in [0, 1) of the generator of the run: a rule that draws
uses it, so that ``rng_seed`` gives the same run again). A rule should depend on nothing else:
a restarted run asks it for its next jobs only. :class:`Pareto` is such a class.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mopt_rs._core import ANGSTROM_TO_BOHR as BOHR_PER_ANGSTROM

__all__ = ["Pareto", "make", "make_priority", "propose", "select", "tasks"]


def _class_of(what: str, spec: str) -> Any:
    """The class ``MODULE:CLASS`` (``spec``) that the setting ``what`` names."""
    module_name, sep, class_name = spec.rpartition(":")
    if not sep or not module_name or not class_name:
        raise ValueError(
            f"{what}=python:{spec}: expected python:MODULE:CLASS (a module that Python imports "
            "and a class in it)"
        )
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise ValueError(f"{what}=python:{spec}: module {module_name} has no {class_name}")
    return cls


def make(spec: str, settings: Mapping[str, str]) -> Any:
    """The method of the class ``MODULE:CLASS`` (``spec``) made with ``settings``."""
    cls = _class_of("method", spec)
    method = cls(dict(settings))
    for needed in ("tasks", "propose"):
        if not callable(getattr(method, needed, None)):
            raise ValueError(f"method=python:{spec}: {cls.__name__} has no method {needed}()")
    return method


def make_priority(spec: str, settings: Mapping[str, str], temperature: float) -> Any:
    """The priority of the class ``MODULE:CLASS`` (``spec``) made with ``settings``."""
    cls = _class_of("priority", spec)
    rule = cls(dict(settings), temperature)
    if not callable(getattr(rule, "select", None)):
        raise ValueError(f"priority=python:{spec}: {cls.__name__} has no method select()")
    return rule


def select(
    rule: Any, candidates: Sequence[Mapping[str, Any]], state: Mapping[str, Any]
) -> tuple[int | None, list[float], str | None]:
    """What ``rule`` chooses: the id of a candidate (``None``: the end), the scores, and the
    reason."""
    found = rule.select([dict(c) for c in candidates], dict(state))
    scores: list[float] = []
    reason = None
    if isinstance(found, Mapping):
        scores = [float(x) for x in found.get("scores") or []]
        reason = None if found.get("reason") is None else str(found["reason"])
        found = found.get("node")
    if scores and (len(scores) != len(candidates) or any(math.isnan(x) for x in scores)):
        raise ValueError(f"select(): {len(scores)} scores for {len(candidates)} candidates")
    if found is None:
        return None, scores, reason
    if isinstance(found, bool) or found not in [c["id"] for c in candidates]:
        raise ValueError(f"select(): {found!r} is not the id of a candidate")
    return int(found), scores, reason


class Pareto:
    """The Pareto front of the candidates as a priority, the example of a class for
    ``priority=python:MODULE:CLASS`` (``priority=python:mopt_rs.mapper_plugins:Pareto``): one of
    the minima that no other beats in energy, jobs started, and tasks left. The built-in
    ``priority=pareto`` is the same rule."""

    def __init__(self, settings: Mapping[str, str], temperature: float) -> None:
        if settings:
            raise ValueError(f"Pareto takes no settings (given: {', '.join(settings)})")

    def select(
        self, candidates: Sequence[Mapping[str, Any]], state: Mapping[str, Any]
    ) -> dict[str, Any]:
        # Smaller is better in every column.
        rows = [(c["energy"], c["visits"], -c["untried"]) for c in candidates]
        front = [
            k
            for k, row in enumerate(rows)
            if not any(
                other != row and all(a <= b for a, b in zip(other, row, strict=True))
                for other in rows
            )
        ]
        chosen = front[min(int(state["random"] * len(front)), len(front) - 1)]
        return {
            "node": candidates[chosen]["id"],
            "scores": [1 / len(front) if k in front else 0.0 for k in range(len(rows))],
            "reason": f"one of the {len(front)} of {len(rows)} minima that no other beats",
        }


def tasks(method: Any, node: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """The tasks of ``node`` as ``(key, description, parameters as JSON)``."""
    out = []
    keys = set()
    for k, task in enumerate(method.tasks(dict(node))):
        if not isinstance(task, Mapping) or "key" not in task:
            raise ValueError(f"tasks(): task {k + 1} is not a dictionary with a key")
        key = str(task["key"])
        if key in keys:
            raise ValueError(f"tasks(): the key {key!r} comes twice")
        keys.add(key)
        out.append((key, str(task.get("description", key)), json.dumps(task.get("parameters", {}))))
    return out


Point = tuple[list[float], list[float] | None]
"""A point for the Rust side: the flat positions in Bohr (or the values of the variables), and
the lattice vectors in Bohr (row by row) where the point has a cell of its own."""


def _point(p: Any, variables: bool, atoms: int) -> Point:
    """A point of a proposal in the units of the Rust side."""
    if variables:
        values = np.asarray(p, dtype=float).ravel()
        return values.tolist(), None
    cell = None
    if isinstance(p, Mapping):
        if p.get("cell") is not None:
            lattice = np.asarray(p["cell"], dtype=float).reshape(3, 3)
            cell = (lattice * BOHR_PER_ANGSTROM).ravel().tolist()
        p = p["positions"]
    positions = np.asarray(p, dtype=float).ravel()
    if positions.size != 3 * atoms:
        raise ValueError(
            f"a point of {positions.size} coordinates for {atoms} atoms ({3 * atoms} coordinates)"
        )
    return (positions * BOHR_PER_ANGSTROM).tolist(), cell


def propose(
    method: Any, job: Mapping[str, Any]
) -> tuple[list[Point], list[list[Point]], list[str]]:
    """What ``job`` proposes: its guesses, its paths, and its notes."""
    start = job["start"]
    variables = start.get("variables") is not None
    atoms = 0 if variables else len(start["symbols"])
    found = method.propose(dict(job)) or {}
    if not isinstance(found, Mapping):
        raise ValueError("propose(): expected a dictionary (guesses, paths, notes)")
    guesses = [_point(p, variables, atoms) for p in found.get("guesses", [])]
    paths: list[list[Point]] = []
    for path in found.get("paths", []):
        if not isinstance(path, Sequence) or isinstance(path, str | bytes):
            raise ValueError("propose(): a path is a list of points")
        paths.append([_point(p, variables, atoms) for p in path])
    notes = [str(n) for n in found.get("notes", [])]
    return guesses, paths, notes
