"""Typed messages between a command and its worker processes.

What crosses the pipe is data and nothing else: a message is a JSON header followed by the raw
numbers of its arrays, and reading one never creates an object other than those listed here,
never imports a module and never calls a function named in the message. (A general object
serializer, such as the one of the standard library, runs code that the data names.)

Layout of a message, integers little-endian::

    8 bytes   b"MOPTIPC1"
    4 bytes   length of the header
    8 bytes   length of the arrays
    header    JSON (UTF-8): {"message": NAME, "fields": {...}, "arrays": [[DTYPE, SHAPE], ...]}
    arrays    the elements of every array, one array after the other, C order

There are three messages, each with fixed fields whose types are checked on both sides:

- :class:`Start` (first, to the worker): the calculator, its options, the module search path;
- :class:`Request` (to the worker): one of :data:`REQUESTS` with its structure and arguments;
- :class:`Reply` (from the worker): ``ok`` with the value, or ``failed`` with the reason.

Values: ``None``, booleans, integers, floats (all bits kept; also NaN and infinities), complex
numbers, strings, paths, lists, tuples, dictionaries with string keys, arrays of the element
types of :data:`DTYPES`, and the records of :data:`RECORDS`. Long strings
(:data:`LONG_TEXT`) go as bytes among the arrays. NumPy scalars become the Python
numbers they hold. Anything else is refused by name before a byte is sent.

MultiOptPy: no counterpart (new in mopt-rs 2.6.0).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import dataclasses
import json
import math
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import IO, Any

import numpy as np

from mopt_rs.calculators.base import Capabilities, ElectronicState, Structure
from mopt_rs.calculators.registry import CalculatorOptions
from mopt_rs.optimize import Evaluation

MAGIC = b"MOPTIPC1"
_HEAD = struct.Struct("<IQ")

MAX_HEADER = 256 * 1024**2
"""Largest header that is read (bytes)."""
MAX_ARRAYS = 32 * 1024**3
"""Largest total size of the arrays of a message that is read (bytes)."""
MAX_DEPTH = 32
"""Deepest nesting of lists, tuples, dictionaries, and records."""
MAX_DIMENSIONS = 8
LONG_TEXT = 64 * 1024
"""Strings from this length on (the files of wavefunctions) travel as bytes beside the arrays:
their characters are not escaped one by one in the header."""

DTYPES: Mapping[str, np.dtype[Any]] = {
    "f8": np.dtype("<f8"),
    "f4": np.dtype("<f4"),
    "c16": np.dtype("<c16"),
    "i8": np.dtype("<i8"),
    "i4": np.dtype("<i4"),
    "u1": np.dtype("u1"),
    "b1": np.dtype("?"),
}
"""The element types of arrays: name in the header and type."""


class IpcError(ValueError):
    """A message that is malformed or holds something that has no place in one."""


@dataclass(frozen=True)
class EngineFacts:
    """What a calculator in a worker says about its engine."""

    name: str
    description: str
    capabilities: Capabilities
    citations: tuple[str, ...]
    checks_stability: bool


@dataclass(frozen=True)
class Start:
    """The first message to a worker."""

    calculator: str
    options: CalculatorOptions
    search_path: list[str]


@dataclass(frozen=True)
class Request:
    """A calculation asked of a worker."""

    kind: str
    structure: Structure
    arguments: tuple[Any, ...]


@dataclass(frozen=True)
class Reply:
    """The answer of a worker."""

    status: str
    value: Any
    evaluations: int


Message = Start | Request | Reply

RECORDS: Mapping[str, type[Any]] = {
    c.__name__: c
    for c in (
        CalculatorOptions,
        Capabilities,
        ElectronicState,
        EngineFacts,
        Evaluation,
        Structure,
    )
}
"""The dataclasses that values may hold, by the name in the header."""

_MESSAGES: Mapping[str, type[Any]] = {c.__name__: c for c in (Start, Request, Reply)}


# --- the checks of the fields -----------------------------------------------------------------

Check = Callable[[Any], bool]


def _is(*types: type[Any]) -> Check:
    # A boolean is an integer for Python; here it is one only where it is asked for.
    def check(value: Any) -> bool:
        return isinstance(value, types) and (bool in types or not isinstance(value, bool))

    return check


def _optional(check: Check) -> Check:
    return lambda value: value is None or check(value)


def _all(container: type[Any], check: Check) -> Check:
    return lambda value: isinstance(value, container) and all(check(v) for v in value)


def _mapping(check: Check) -> Check:
    return lambda value: (
        isinstance(value, Mapping)
        and all(isinstance(k, str) and check(v) for k, v in value.items())
    )


def _array(*shapes: tuple[int | None, ...], kinds: str = "f") -> Check:
    """An array of one of ``shapes`` (``None``: any length) and of one of the ``kinds``."""

    def check(value: Any) -> bool:
        return (
            isinstance(value, np.ndarray)
            and value.dtype.kind in kinds
            and (
                not shapes
                or any(
                    len(shape) == value.ndim
                    and all(n is None or n == m for n, m in zip(shape, value.shape, strict=True))
                    for shape in shapes
                )
            )
        )

    return check


def _anything(_: Any) -> bool:
    return True


_TEXT = _is(str)
_INTEGER = _is(int)
_NUMBER = _is(int, float)
_FLAG = _is(bool)
_TEXTS = _all(tuple, _TEXT)

_FIELDS: Mapping[type[Any], Mapping[str, Check]] = {
    Capabilities: {f.name: _FLAG for f in dataclasses.fields(Capabilities)},
    ElectronicState: {"charge": _INTEGER, "multiplicity": _INTEGER},
    Structure: {
        "symbols": _TEXTS,
        "numbers": _array((None,), kinds="i"),
        "positions_bohr": _array((None, 3)),
        "state": _is(ElectronicState),
        "cell_bohr": _optional(_array((3, 3))),
        "pbc": lambda v: _all(tuple, _FLAG)(v) and len(v) == 3,
        "excited_state": _INTEGER,
        "label": _TEXT,
    },
    Evaluation: {
        "energy": _NUMBER,
        "gradient": _array((None,), (None, 3)),
        "hessian": _optional(_array((None, None), (None, 3, None, 3))),
        "spin_square": _optional(_NUMBER),
        "output": _optional(_TEXT),
        "stress": _optional(_array((3, 3))),
        "notes": _TEXTS,
    },
    EngineFacts: {
        "name": _TEXT,
        "description": _TEXT,
        "capabilities": _is(Capabilities),
        "citations": _TEXTS,
        "checks_stability": _FLAG,
    },
    CalculatorOptions: {
        "method": _optional(_TEXT),
        "basis": _optional(_TEXT),
        "sub_basis": _mapping(_TEXT),
        "ecp": _mapping(_TEXT),
        "unrestricted": _FLAG,
        "grid_level": _optional(_INTEGER),
        "threads": _optional(_INTEGER),
        "memory": _optional(_TEXT),
        "solvation": _optional(lambda v: isinstance(v, tuple) and len(v) == 2 and _TEXT(v[0])),
        "software_paths": _mapping(_is(str, PurePath)),
        "hessian_step_bohr": _NUMBER,
        "hessian_method": _TEXT,
        "hessian_differences": _optional(_TEXT),
        "stability": _INTEGER,
        "stability_external": _TEXT,
        "extra": _mapping(_anything),
        "model_atoms": _optional(_all(tuple, _INTEGER)),
        "model_links": _all(
            tuple,
            lambda v: (
                isinstance(v, tuple)
                and len(v) == 3
                and _INTEGER(v[0])
                and _INTEGER(v[1])
                and _NUMBER(v[2])
            ),
        ),
        "model_link_placement": _TEXT,
    },
    Start: {
        "calculator": _TEXT,
        "options": _is(CalculatorOptions),
        "search_path": _all(list, _TEXT),
    },
    Request: {
        "kind": lambda v: isinstance(v, str) and v in REQUESTS,
        "structure": _is(Structure),
        "arguments": _is(tuple),
    },
    Reply: {
        "status": lambda v: v in ("ok", "failed"),
        "value": _anything,
        "evaluations": lambda v: _INTEGER(v) and v >= 0,
    },
}

_COUNT: Check = lambda v: _INTEGER(v) and v >= 0  # noqa: E731
_TABLE = _mapping(_anything)


def _embedded(value: Any) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], Evaluation)
        and _array()(value[1])
    )


REQUESTS: Mapping[str, tuple[tuple[Check, ...], Check]] = {
    # kind: (the checks of the arguments, the check of the value)
    "evaluate": ((_FLAG, _FLAG, _FLAG), _is(Evaluation)),
    "embedded": (
        (
            _array((None, 3), (None,)),
            _array((None,)),
            _all(list, _optional(_TEXT)),
            _FLAG,
        ),
        _embedded,
    ),
    "orbitals": ((), _optional(_TABLE)),
    "excitation_energies": ((), _optional(_all(list, _NUMBER))),
    "transitions": ((_COUNT,), _optional(_all(list, _TABLE))),
    "state_characters": ((_COUNT,), _optional(_TABLE)),
    "cubic_contractions": (
        (
            _array((None, None), (None, None, 3)),
            _all(list, lambda v: _all(tuple, _COUNT)(v) and len(v) == 3),
        ),
        _optional(_all(list, _NUMBER)),
    ),
}
"""What can be asked of a worker."""


def _checked(record: Any) -> Any:
    """``record`` when every field has the type it must have."""
    cls = type(record)
    for name, check in _FIELDS[cls].items():
        value = getattr(record, name)
        if not check(value):
            raise IpcError(f"{cls.__name__}.{name}: {_kind(value)} has no place here")
    if isinstance(record, Structure):
        n = len(record.symbols)
        if len(record.numbers) != n or len(record.positions_bohr) != n:
            raise IpcError(f"Structure: {n} symbols, and arrays of other lengths")
    if isinstance(record, Request):
        checks = REQUESTS[record.kind][0]
        if len(record.arguments) != len(checks):
            raise IpcError(
                f"request '{record.kind}': {len(record.arguments)} arguments ({len(checks)} expected)"
            )
        for k, (argument, check) in enumerate(zip(record.arguments, checks, strict=True), 1):
            if not check(argument):
                raise IpcError(
                    f"request '{record.kind}', argument {k}: {_kind(argument)} has no place here"
                )
    if isinstance(record, Reply) and record.status == "failed" and not _TEXT(record.value):
        raise IpcError("Reply: a failure without its reason")
    return record


def check_answer(kind: str, value: Any) -> Any:
    """``value`` when it is what a request of this ``kind`` returns."""
    if not REQUESTS[kind][1](value):
        raise IpcError(f"the answer to '{kind}': {_kind(value)} was not expected")
    return value


def _kind(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return f"an array of {value.dtype} with shape {value.shape}"
    return f"a value of type {type(value).__name__}"


# --- writing ----------------------------------------------------------------------------------


def _pack(value: Any, arrays: list[np.ndarray[Any, Any]], where: str, depth: int = 0) -> Any:
    """``value`` as JSON; its arrays are appended to ``arrays``. Objects of the header are
    all ``{"$": KIND, "v": ...}``."""
    if depth > MAX_DEPTH:
        raise IpcError(f"{where}: nested more than {MAX_DEPTH} deep")
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, bool | str):
        if isinstance(value, str) and len(value) >= LONG_TEXT:
            try:
                data = str(value).encode()
            except UnicodeEncodeError:  # lone surrogates: the header escapes them
                return str(value)
            arrays.append(np.frombuffer(data, dtype=np.uint8))
            return {"$": "text", "v": len(arrays) - 1}
        # A subclass (an enumeration of strings, say) goes as the plain value.
        return str(value) if isinstance(value, str) else value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        value = float(value)
        return value if math.isfinite(value) else {"$": "float", "v": repr(value)}
    if isinstance(value, complex):
        parts = [_pack(x, arrays, where, depth + 1) for x in (value.real, value.imag)]
        return {"$": "complex", "v": parts}
    if isinstance(value, PurePath):
        return {"$": "path", "v": str(value)}
    if isinstance(value, np.ndarray):
        for name, dtype in DTYPES.items():
            if value.dtype.newbyteorder("<") == dtype:
                arrays.append(np.ascontiguousarray(value, dtype=dtype).reshape(value.shape))
                return {"$": "array", "v": [len(arrays) - 1, name]}
        raise IpcError(f"{where}: {_kind(value)} cannot be sent to another process")
    if isinstance(value, tuple | list):
        items = [_pack(v, arrays, f"{where}[{k}]", depth + 1) for k, v in enumerate(value)]
        return {"$": "tuple", "v": items} if isinstance(value, tuple) else items
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise IpcError(f"{where}: the key {k!r} is not a string")
            out[str(k)] = _pack(v, arrays, f"{where}[{k!r}]", depth + 1)
        return {"$": "dict", "v": out}
    if RECORDS.get(type(value).__name__) is type(value):
        _checked(value)
        name = type(value).__name__
        return {
            "$": name,
            "v": {
                f: _pack(getattr(value, f), arrays, f"{name}.{f}", depth + 1)
                for f in _FIELDS[type(value)]
            },
        }
    raise IpcError(f"{where}: {_kind(value)} cannot be sent to another process")


def _plain(message: Message) -> Message:
    """``message`` with the arguments of a request as the plain arrays and lists that its
    checks are written for (a caller may give nested lists)."""
    if isinstance(message, Request) and message.kind in ("embedded", "cubic_contractions"):
        a = list(message.arguments)
        numbers = 2 if message.kind == "embedded" else 1
        a[:numbers] = [np.asarray(x, dtype=np.float64) for x in a[:numbers]]
        if message.kind == "embedded":
            a[2] = list(a[2])
            a[3] = bool(a[3])
        else:
            a[1] = [tuple(int(i) for i in t) for t in a[1]]
        return dataclasses.replace(message, arguments=tuple(a))
    if isinstance(message, Request):
        plain = tuple(x.item() if isinstance(x, np.generic) else x for x in message.arguments)
        return dataclasses.replace(message, arguments=plain)
    return message


def encode(message: Message) -> list[bytes | memoryview]:
    """The bytes of ``message``, in pieces; :class:`IpcError` when it holds something that
    cannot be sent (nothing has been written then)."""
    message = _checked(_plain(message))
    arrays: list[np.ndarray[Any, Any]] = []
    name = type(message).__name__
    fields = {f: _pack(getattr(message, f), arrays, f) for f in _FIELDS[type(message)]}
    names = {dtype: key for key, dtype in DTYPES.items()}
    header = json.dumps(
        {
            "message": name,
            "fields": fields,
            "arrays": [[names[a.dtype], list(a.shape)] for a in arrays],
        },
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    size = sum(a.nbytes for a in arrays)
    if len(header) > MAX_HEADER or size > MAX_ARRAYS:
        raise IpcError(f"{name}: too large for a message ({len(header)} and {size} bytes)")
    pieces: list[bytes | memoryview] = [MAGIC + _HEAD.pack(len(header), size), header]
    pieces.extend(memoryview(a.reshape(-1)).cast("B") for a in arrays if a.nbytes)
    return pieces


def send(stream: IO[bytes], message: Message) -> None:
    """Write ``message``."""
    write(stream, encode(message))


def write(stream: IO[bytes], pieces: list[bytes | memoryview]) -> None:
    """Write the pieces of :func:`encode`."""
    for piece in pieces:
        stream.write(piece)
    stream.flush()


# --- reading ----------------------------------------------------------------------------------


def _read(stream: IO[bytes], size: int) -> bytearray:
    """Exactly ``size`` bytes; ``EOFError`` when the other side has closed. The memory grows
    with what arrives, so a wrong length alone allocates nothing large."""
    out = bytearray()
    while len(out) < size:
        piece = stream.read(min(size - len(out), 64 * 1024**2))
        if not piece:
            raise EOFError
        out += piece
    return out


def _unpack(value: Any, arrays: list[np.ndarray[Any, Any]], depth: int = 0) -> Any:
    if depth > MAX_DEPTH:
        raise IpcError(f"nested more than {MAX_DEPTH} deep")
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list):
        return [_unpack(v, arrays, depth + 1) for v in value]
    if set(value) != {"$", "v"} or not isinstance(value["$"], str):
        raise IpcError("an object without its kind")
    kind, v = value["$"], value["v"]
    if kind == "float" and v in ("nan", "inf", "-inf"):
        return float(v)
    if kind == "complex" and isinstance(v, list) and len(v) == 2:
        re, im = (_unpack(x, arrays, depth + 1) for x in v)
        if _NUMBER(re) and _NUMBER(im):
            return complex(re, im)
    if kind == "path" and isinstance(v, str):
        return Path(v)
    if kind == "tuple" and isinstance(v, list):
        return tuple(_unpack(x, arrays, depth + 1) for x in v)
    if kind == "dict" and isinstance(v, dict):
        return {k: _unpack(x, arrays, depth + 1) for k, x in v.items()}
    if kind == "array" and isinstance(v, list) and len(v) == 2:
        k, dtype = v
        known = DTYPES.get(dtype) if isinstance(dtype, str) else None
        if known is not None and _COUNT(k) and k < len(arrays) and known == arrays[k].dtype:
            return arrays[k]
    if kind == "text" and _COUNT(v) and v < len(arrays) and arrays[v].dtype == np.uint8:
        try:
            return arrays[v].tobytes().decode()
        except UnicodeDecodeError:
            raise IpcError("a text that is not UTF-8") from None
    if kind in RECORDS and isinstance(v, dict):
        return _record(RECORDS[kind], v, arrays, depth)
    raise IpcError(f"a value of the unknown or malformed kind {kind[:40]!r}")


def _record(
    cls: type[Any], fields: dict[str, Any], arrays: list[np.ndarray[Any, Any]], depth: int
) -> Any:
    wanted = _FIELDS[cls]
    if set(fields) != set(wanted):
        raise IpcError(f"{cls.__name__}: the fields are not those of this version")
    values = {k: _unpack(v, arrays, depth + 1) for k, v in fields.items()}
    try:
        return _checked(cls(**values))
    except IpcError:
        raise
    except (TypeError, ValueError) as error:
        raise IpcError(f"{cls.__name__}: {error}") from None


def _array_sizes(listed: Any) -> list[tuple[np.dtype[Any], tuple[int, ...], int]]:
    out = []
    if not isinstance(listed, list):
        raise IpcError("the list of the arrays is malformed")
    for one in listed:
        if not (isinstance(one, list) and len(one) == 2 and isinstance(one[0], str)):
            raise IpcError("the list of the arrays is malformed")
        dtype, shape = DTYPES.get(one[0]), one[1]
        if dtype is None:
            raise IpcError(f"arrays of {one[0][:40]!r} are not exchanged")
        if not _all(list, _COUNT)(shape) or len(shape) > MAX_DIMENSIONS:
            raise IpcError("an array with a malformed shape")
        out.append((dtype, tuple(shape), math.prod(shape) * dtype.itemsize))
    return out


def receive(stream: IO[bytes], expected: type[Any]) -> Any:
    """The next message, which must be of the type ``expected``; ``EOFError`` when the other
    side has closed, :class:`IpcError` for anything that is not such a message."""
    head = _read(stream, len(MAGIC) + _HEAD.size)
    if head[: len(MAGIC)] != MAGIC:
        raise IpcError("this is not a message of mopt-rs")
    header_size, arrays_size = _HEAD.unpack(head[len(MAGIC) :])
    if header_size > MAX_HEADER or arrays_size > MAX_ARRAYS:
        raise IpcError(f"a message of {header_size} and {arrays_size} bytes is too large")

    def constant(text: str) -> Any:
        raise IpcError(f"the number {text} in a header")

    try:
        header = json.loads(_read(stream, header_size).decode(), parse_constant=constant)
    except IpcError:
        raise
    except (ValueError, RecursionError) as error:
        raise IpcError(f"the header is not JSON: {error}") from None
    if not isinstance(header, dict) or set(header) != {"message", "fields", "arrays"}:
        raise IpcError("the header is malformed")
    if header["message"] != expected.__name__ or expected.__name__ not in _MESSAGES:
        raise IpcError(f"{str(header['message'])[:40]!r} where a {expected.__name__} is expected")
    if not isinstance(header["fields"], dict):
        raise IpcError("the header is malformed")
    sizes = _array_sizes(header["arrays"])
    if sum(size for _, _, size in sizes) != arrays_size:
        raise IpcError("the sizes of the arrays do not add up to that of the message")
    arrays = [
        np.frombuffer(_read(stream, size), dtype=dtype).reshape(shape)
        for dtype, shape, size in sizes
    ]
    return _record(expected, header["fields"], arrays, 0)
