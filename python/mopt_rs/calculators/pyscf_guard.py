"""What PySCF would run as Python in the files and texts it is given, kept from it.

PySCF evaluates numbers of a basis set or core potential that are no plain numbers, and the
molecule in a checkpoint file, as Python (2.9.0: ``gto/basis/parse_*.py``, ``gto/mole.py``). It has
a switch for the former, ``DISABLE_EVAL``, which is set here. A checkpoint file is read before PySCF
reads it, and refused unless it holds data only.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import ast
import json
import os
import sys

__all__ = ["CONFIGURATION_FILE", "check_checkpoint", "disable_eval", "is_data"]

CONFIGURATION_FILE = ".pyscf_conf.py"
"""The file of the working directory that PySCF runs when it is imported."""
_EVALUATED = ("atom", "basis", "ecp", "pseudo")


def disable_eval() -> None:
    """Set the switch of PySCF against the evaluation of texts, in every module that has it."""
    import pyscf.__config__
    import pyscf.gto.basis

    setattr(pyscf.__config__, "DISABLE_EVAL", True)  # noqa: B010 (it has no such name of its own)
    for name, module in list(sys.modules.items()):
        if name.startswith("pyscf.") and hasattr(module, "DISABLE_EVAL"):
            setattr(module, "DISABLE_EVAL", True)  # noqa: B010 (unknown to the type checker)


def _is_number_call(function: ast.expr) -> bool:
    """``array`` or a number of numpy as it prints itself (``np.float64``)."""
    if isinstance(function, ast.Name):
        return function.id == "array"
    return (
        isinstance(function, ast.Attribute)
        and isinstance(function.value, ast.Name)
        and function.value.id in ("np", "numpy")
        and function.attr in ("array", "float64", "float32", "int64", "int32", "str_")
    )


def _is_data(node: ast.expr | None) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, ast.USub | ast.UAdd) and _is_data(node.operand)
    if isinstance(node, ast.List | ast.Tuple):
        return all(_is_data(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(_is_data(e) for e in [*node.keys, *node.values])
    if isinstance(node, ast.Call):
        return (
            _is_number_call(node.func) and not node.keywords and all(_is_data(e) for e in node.args)
        )
    return False


def is_data(text: str) -> bool:
    """Whether ``text`` is an expression of data alone: numbers, texts, lists, tuples, dictionaries,
    and arrays and numbers of numpy made of them."""
    try:
        return _is_data(ast.parse(text.strip(), mode="eval").body)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False


def check_checkpoint(path: str) -> None:
    """Refuse the checkpoint file ``path`` if PySCF would run something in it."""
    if not os.path.isfile(path):
        return
    import h5py

    with h5py.File(path, "r") as file:
        if "mol" not in file:
            return
        stored = file["mol"][()]
    text = stored.decode("utf-8", "replace") if isinstance(stored, bytes) else str(stored)
    try:
        molecule = json.loads(text)
        safe = isinstance(molecule, dict) and all(
            molecule.get(key) is None or is_data(str(molecule[key])) for key in _EVALUATED
        )
    except ValueError:
        # The format of old versions, which PySCF evaluates as a whole.
        safe = is_data(text)
    if not safe:
        raise ValueError(
            f"the checkpoint file {path} holds more than data where PySCF evaluates it as Python: "
            "it is not read (write it again with a PySCF of today if it is yours)"
        )
