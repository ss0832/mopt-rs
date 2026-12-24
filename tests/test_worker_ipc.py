"""The messages between a command and its worker processes (``mopt_rs.calculators.ipc``): every
value comes back with all its bits, and what is not a message of the expected type is refused
without running anything it names.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import ast
import io
import json
import os
import pickle
import struct
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import mopt_rs
from mopt_rs.calculators import CalculatorError, CalculatorOptions, Structure, WorkerCalculator, ipc
from mopt_rs.calculators.base import Capabilities, ElectronicState
from mopt_rs.calculators.ipc import EngineFacts, IpcError, Reply, Request, Start
from mopt_rs.optimize import Evaluation

HEAD = struct.Struct("<IQ")


def through(message: Any) -> Any:
    """``message`` written and read again."""
    stream = io.BytesIO()
    ipc.send(stream, message)
    stream.seek(0)
    found = ipc.receive(stream, type(message))
    assert stream.read() == b""
    return found


def value_through(value: Any) -> Any:
    return through(Reply("ok", value, 3)).value


def same(a: Any, b: Any) -> bool:
    """Equal in type and in every bit."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, float):
        return struct.pack("<d", a) == struct.pack("<d", b)
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if hasattr(a, "__dataclass_fields__"):
        return all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    return bool(a == b)


def water(**extra: Any) -> Structure:
    x = [0.0, 0.0, 0.2, 0.0, 1.4, -0.9, 0.0, -1.4, -0.9]
    return Structure.build(["O", "H", "H"], x, **extra)


def raw(header: Any, body: bytes = b"", size: int | None = None) -> io.BytesIO:
    """A message made by hand."""
    text = header if isinstance(header, bytes) else json.dumps(header).encode()
    return io.BytesIO(
        ipc.MAGIC + HEAD.pack(len(text), len(body) if size is None else size) + text + body
    )


def reply(value: Any, arrays: Any = (), status: str = "ok") -> dict[str, Any]:
    return {
        "message": "Reply",
        "fields": {"status": status, "value": value, "evaluations": 0},
        "arrays": list(arrays),
    }


def test_every_value_comes_back_with_all_its_bits() -> None:
    values: list[Any] = [
        None,
        True,
        -(2**70),
        0.1 + 0.2,
        5e-324,
        -0.0,
        float("inf"),
        float("-inf"),
        complex(1.5, float("inf")),
        "結合 \u0000 \U0001f9ea",
        Path("a") / "b.xyz",
        [1, 1.0, "1", (2, [3, ()])],
        {"$": 1, "v": {"$": "tuple", "v": []}, "": None},
        np.random.default_rng(1).normal(size=(4, 3)),
        np.array([np.nan, -0.0, np.inf]),
        np.arange(6, dtype=np.int64).reshape(2, 3),
        np.array([[1 + 2j]]),
        np.array([True, False]),
        np.array(2.5),
        np.zeros((0, 3)),
    ]
    for value in values:
        assert same(value_through(value), value), value
    assert np.isnan(value_through(float("nan")))
    # The memory order and the byte order are not kept, the elements are.
    a = np.arange(12.0).reshape(3, 4)
    for other in (np.asfortranarray(a), a[::2, ::-1], a.astype(">f8")):
        assert np.array_equal(value_through(other), other)
    # A NumPy scalar is the number it holds, and a received array can be written to.
    assert same(value_through([np.float64(0.1), np.int32(3), np.bool_(True)]), [0.1, 3, True])
    got = value_through(a)
    got[0, 0] = 9.0


def test_long_texts_travel_as_bytes() -> None:
    long = "é orbital\n" * ipc.LONG_TEXT
    header = len(ipc.encode(Reply("ok", {"wavefunction": long}, 1))[1])
    assert header < 500
    for text in (long, long[: ipc.LONG_TEXT], long[: ipc.LONG_TEXT - 1], "\ud800" * ipc.LONG_TEXT):
        assert value_through({"wavefunction": text}) == {"wavefunction": text}
    for listed, body in (
        ([["u1", [2]]], b"\xff\xfe"),
        ([["f8", [1]]], bytes(8)),
        ([], b""),
    ):
        with pytest.raises(IpcError):
            ipc.receive(raw(reply({"$": "text", "v": 0}, listed), body), Reply)


def test_the_records_come_back() -> None:
    cell = np.diag([9.0, 10.0, 11.0])
    structure = water(charge=1, multiplicity=2, cell_bohr=cell, excited_state=2)
    evaluation = Evaluation(
        -76.4, np.ones((3, 3)), np.eye(9), 0.75, "printed\n", np.eye(3), ("a note",)
    )
    options = CalculatorOptions(
        method="b3lyp",
        basis="def2-svp",
        sub_basis={"I": "lanl2dz"},
        solvation=("alpb", "water"),
        software_paths={"orca": "/opt/orca"},
        extra={"delay": 0.5, "nested": {"a": [1, (2.0, None)]}},
        model_atoms=(0, 2),
        model_links=((0, 1, 0.72),),
    )
    facts = EngineFacts("e", "an engine", Capabilities(pbc=True), ("a paper",), False)
    for value in (structure, evaluation, options, facts, structure.state):
        assert same(value_through(value), value)
    start = Start("pyscf", options, ["", "/somewhere"])
    assert same(through(start), start)
    request = Request("evaluate", structure, (True, False, True))
    assert same(through(request), request)
    # Every field of the records has a check: a new one cannot be forgotten.
    for cls in (*ipc.RECORDS.values(), Start, Request, Reply):
        assert set(ipc._FIELDS[cls]) == {f.name for f in fields(cls)}, cls


def test_a_value_without_a_place_is_refused_before_anything_is_written() -> None:
    class Thing:
        pass

    deep: Any = 1.0
    for _ in range(ipc.MAX_DEPTH + 2):
        deep = [deep]
    for value, words in [
        (Thing(), "Thing"),
        (print, "builtin_function"),
        ({"a": [Thing()]}, r"value\['a'\]\[0\].*Thing"),
        ({1: 2}, "not a string"),
        ({1, 2}, "set"),
        (b"bytes", "bytes"),
        (np.array([Thing()], dtype=object), "object"),
        (np.array(["text"]), "<U4"),
        (deep, "nested"),
    ]:
        stream = io.BytesIO()
        with pytest.raises(IpcError, match=words):
            ipc.send(stream, Reply("ok", value, 0))
        assert stream.getvalue() == b""
    for message, words in [
        (Request("run", water(), ()), "Request.kind"),
        (Request("evaluate", water(), (True,)), "1 arguments"),
        (Request("evaluate", water(), (1, 2, 3)), "argument 1"),
        (Request("transitions", water(), (-1,)), "argument 1"),
        (Reply("ok", None, -1), "evaluations"),
        (Reply("failed", 3, 0), "reason"),
        (Request("orbitals", replace(water(), numbers=np.array([8, 1])), ()), "other lengths"),
    ]:
        with pytest.raises(IpcError, match=words):
            ipc.send(io.BytesIO(), message)


class _Trap:
    """Would write a file when it is unpickled."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __reduce__(self) -> Any:
        return (os.mkdir, (str(self.path),))


def test_a_pickled_object_is_not_loaded(tmp_path: Path) -> None:
    trap = tmp_path / "loaded"
    data = pickle.dumps(_Trap(trap))
    for stream in (
        io.BytesIO(struct.pack("<Q", len(data)) + data + bytes(64)),
        raw(data),
        raw(reply(None, [["O", [1]]]), data),
    ):
        with pytest.raises(IpcError):
            ipc.receive(stream, Reply)
    assert not trap.exists()
    # Nor by a worker process that gets it as its first message.
    code = "from mopt_rs.calculators.workers import serve; raise SystemExit(serve())"
    run = subprocess.run(
        [sys.executable, "-c", code],
        input=struct.pack("<Q", len(data)) + data + bytes(64),
        capture_output=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
        timeout=120,
    )
    assert run.returncode == 2 and b"not a message" in run.stderr and run.stdout == b""
    assert not trap.exists()


def test_the_package_uses_no_loader_that_runs_code() -> None:
    root = Path(mopt_rs.__file__).parent
    found = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            found += [
                f"{path.relative_to(root)}: {n}"
                for n in names
                if n.split(".")[0]
                in ("pickle", "_pickle", "marshal", "shelve", "dill", "cloudpickle")
            ]
    assert found == []


def test_malformed_messages_are_refused() -> None:
    state = {"$": "ElectronicState", "v": {"charge": 0, "multiplicity": 1}}
    assert ipc.receive(raw(reply(state)), Reply).value == ElectronicState()
    array = [["f8", [2]]]
    here = {"$": "array", "v": [0, "f8"]}
    assert ipc.receive(raw(reply(here, array), bytes(16)), Reply).value.shape == (2,)
    nested: Any = 0
    for _ in range(ipc.MAX_DEPTH + 5):
        nested = [nested]
    bad: list[io.BytesIO] = [
        raw(b"not json"),
        raw(b"[" * 200000),
        raw(b"\xff\xfe"),
        raw([]),
        raw({"message": "Reply"}),
        raw({**reply(None), "more": 1}),
        raw({**reply(None), "message": "Start"}),
        raw({**reply(None), "fields": []}),
        raw(
            b'{"message":"Reply","fields":{"status":"ok","value":NaN,"evaluations":0},"arrays":[]}'
        ),
        raw(reply(None, status="maybe")),
        raw(reply({"a": 1})),
        raw(reply({"$": "os.system", "v": "echo"})),
        raw(reply({"$": "Structure", "v": {}})),
        raw(reply({"$": "float", "v": "1"})),
        raw(reply({**state, "v": {"charge": 0, "multiplicity": 0}})),
        raw(reply({**state, "v": {"charge": 0, "multiplicity": True}})),
        raw(reply({**state, "v": {"charge": 0, "multiplicity": 1, "x": 1}})),
        raw(reply(nested)),
        raw(reply(here)),
        raw(reply({"$": "array", "v": [-1, "f8"]}, array), bytes(16)),
        raw(reply({"$": "array", "v": [0, "i8"]}, array), bytes(16)),
        raw(reply({"$": "array", "v": [0, ["f8"]]}, array), bytes(16)),
        raw(reply(None, [["O", [2]]]), bytes(16)),
        raw(reply(None, [["f8", [-2]]]), bytes(16)),
        raw(reply(None, [["f8", [1] * 9]]), bytes(8)),
        raw(reply(None, [["f8", [2**40, 2**40]]]), bytes(16)),
        raw(reply(None, array), bytes(8)),
        raw(reply(None), size=ipc.MAX_ARRAYS + 1),
        io.BytesIO(ipc.MAGIC + HEAD.pack(ipc.MAX_HEADER + 1, 0)),
        io.BytesIO(bytes(64)),
    ]
    for k, stream in enumerate(bad):
        with pytest.raises(IpcError):
            ipc.receive(stream, Reply)
            pytest.fail(f"message {k} was read")


def test_a_message_that_ends_early_is_the_end_of_the_other_side() -> None:
    stream = io.BytesIO()
    ipc.send(stream, Reply("ok", np.ones(5), 1))
    data = stream.getvalue()
    for size in range(len(data)):
        with pytest.raises(EOFError):
            ipc.receive(io.BytesIO(data[:size]), Reply)


def test_an_option_that_cannot_be_sent_is_named() -> None:
    options = CalculatorOptions(extra={"hook": print})
    with pytest.raises(CalculatorError, match=r"CalculatorOptions.extra\['hook'\]"):
        WorkerCalculator("engine:slow_engine:Slow", options, workers=2)
