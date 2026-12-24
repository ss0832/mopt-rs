"""Start structures of the electron self-exchange pairs of ``run_pairs.py``.

Writes ``NAME.xyz`` for every pair of ``pairs.json``: two equal molecules built from standard bond
lengths and angles, the second one the inverted image of the first on the axis between them
(for the octahedral complexes a threefold axis, so that their faces are staggered). The runs
optimize the molecules, so the structures need not be better than that.

    python build_pairs.py OUTPUT_DIRECTORY

Needs numpy. This file is part of mopt-rs.
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

Atoms = list[tuple[str, np.ndarray]]


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors across ``axis``."""
    helper = np.eye(3)[int(np.argmin(np.abs(axis)))]
    u = unit(np.cross(axis, helper))
    return u, np.cross(axis, u)


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    a = unit(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


OCTAHEDRON = [s * np.eye(3)[k] for k in range(3) for s in (1.0, -1.0)]


def two_hydrogens(
    centre: np.ndarray, first: np.ndarray, second: np.ndarray, length: float
) -> Atoms:
    """The two hydrogens of a tetrahedral atom bonded to ``first`` and ``second``."""
    a, b = unit(first - centre), unit(second - centre)
    back, normal = -unit(a + b), unit(np.cross(a, b))
    half = np.radians(54.0)
    return [
        ("H", centre + length * (np.cos(half) * back + s * np.sin(half) * normal)) for s in (1, -1)
    ]


def ammonia(direction: np.ndarray, length: float) -> Atoms:
    n = length * direction
    u, v = frame(direction)
    out: Atoms = [("N", n)]
    for k in range(3):
        t = 2 * np.pi * k / 3
        across = np.cos(t) * u + np.sin(t) * v
        out.append(
            ("H", n + 1.02 * (np.cos(np.radians(68)) * direction + np.sin(np.radians(68)) * across))
        )
    return out


def hexaaqua(metal: str, length: float) -> Atoms:
    out: Atoms = [(metal, np.zeros(3))]
    for d in OCTAHEDRON:
        # The planes of the water molecules as in the point group Th.
        across = np.roll(np.abs(d), 1)
        out.append(("O", length * d))
        for s in (1, -1):
            half = np.radians(54.0)
            out.append(("H", length * d + 0.97 * (np.cos(half) * d + s * np.sin(half) * across)))
    return out


def hexaammine(metal: str, length: float) -> Atoms:
    out: Atoms = [(metal, np.zeros(3))]
    for d in OCTAHEDRON:
        out += ammonia(d, length)
    return out


def ring(centre: np.ndarray, x: np.ndarray, y: np.ndarray, radius: float) -> list[np.ndarray]:
    return [
        centre + radius * (np.cos(np.pi * k / 3) * x + np.sin(np.pi * k / 3) * y) for k in range(6)
    ]


def pentaammine_pyridine(metal: str, length: float) -> Atoms:
    out: Atoms = [(metal, np.zeros(3))]
    z = np.array([0.0, 0.0, 1.0])
    for d in OCTAHEDRON:
        if d[2] < 0.5:
            out += ammonia(d, length)
    flat = unit(np.array([1.0, 1.0, 0.0]))
    n = (length - 0.05) * z
    centre = n + 1.39 * z
    for k, p in enumerate(ring(centre, -z, flat, 1.39)):
        out.append(("N" if k == 0 else "C", p))
        if k:
            out.append(("H", centre + (p - centre) * (1.39 + 1.08) / 1.39))
    return out


CHELATES = [(0, 2), (1, 4), (3, 5)]  # +x +y, -x +z, -y -z of OCTAHEDRON


def tris_ethylenediamine(metal: str, length: float) -> Atoms:
    out: Atoms = [(metal, np.zeros(3))]
    for i, j in CHELATES:
        a, b = OCTAHEDRON[i], OCTAHEDRON[j]
        n1, n2 = length * a, length * b
        out1, side = unit(a + b), unit(b - a)
        normal = np.cross(out1, side)
        middle = 0.5 * (n1 + n2)
        # The two carbons on both sides of the plane of the metal and the nitrogens.
        half_cc, twist = 0.765, np.radians(27.0)
        along = np.cos(twist) * side + np.sin(twist) * normal
        gap = 0.5 * np.linalg.norm(n2 - n1)
        reach = np.sqrt(
            max(
                1.49**2 - (gap - half_cc * np.cos(twist)) ** 2 - (half_cc * np.sin(twist)) ** 2, 0.1
            )
        )
        c1 = middle + reach * out1 - half_cc * along
        c2 = middle + reach * out1 + half_cc * along
        out += [("N", n1), ("N", n2), ("C", c1), ("C", c2)]
        out += two_hydrogens(n1, np.zeros(3), c1, 1.02) + two_hydrogens(n2, np.zeros(3), c2, 1.02)
        out += two_hydrogens(c1, n1, c2, 1.09) + two_hydrogens(c2, n2, c1, 1.09)
    return out


def bipyridine() -> list[tuple[str, np.ndarray]]:
    """cis-2,2'-bipyridine in the xy plane, its two nitrogens at +-y and the metal towards -x."""
    half: list[tuple[str, np.ndarray]] = []
    # One pyridine ring; C2 at (0, 0.735), the bond C2-C2' along y.
    turn = np.radians(5.0)  # bends the rings a little towards the metal
    c2 = np.array([0.0, 0.735, 0.0])
    towards = np.array([np.sin(turn), np.cos(turn), 0.0])
    centre = c2 + 1.39 * towards
    x, y = -towards, np.array([-np.cos(turn), np.sin(turn), 0.0])
    points = ring(centre, x, y, 1.39)
    # points[0] is C2, points[1] towards the metal is N.
    if points[1][0] > points[5][0]:
        points = [points[0], *points[:0:-1]]
    for k, p in enumerate(points):
        half.append(("N" if k == 1 else "C", p))
        if k > 1:
            half.append(("H", centre + (p - centre) * (1.39 + 1.08) / 1.39))
    mirror = np.array([1.0, -1.0, 1.0])
    return half + [(s, p * mirror) for s, p in half]


def tris_bipyridine(metal: str, length: float) -> Atoms:
    ligand = bipyridine()
    n = next(p for s, p in ligand if s == "N")
    # The metal on the x axis at the bond length from both nitrogens.
    metal_x = n[0] - np.sqrt(length**2 - n[1] ** 2)
    out: Atoms = [(metal, np.zeros(3))]
    for i, j in CHELATES:
        a, b = OCTAHEDRON[i], OCTAHEDRON[j]
        x, y = unit(a + b), unit(b - a)
        z = np.cross(x, y)
        basis = np.column_stack([x, y, z])
        out += [(s, basis @ (p - np.array([metal_x, 0.0, 0.0]))) for s, p in ligand]
    return out


def metallocene(metal: str, height: float) -> Atoms:
    out: Atoms = [(metal, np.zeros(3))]
    for s in (1, -1):
        for k in range(5):
            t = 2 * np.pi * k / 5
            d = np.array([np.cos(t), np.sin(t), 0.0])
            out.append(("C", 1.215 * d + s * height * np.array([0, 0, 1.0])))
            out.append(("H", 2.295 * d + s * height * np.array([0, 0, 1.0])))
    return out


def planar(rows: list[tuple[str, float, float]]) -> Atoms:
    """A planar molecule across the z axis."""
    return [(s, np.array([x, y, 0.0])) for s, x, y in rows]


def mirrored(rows: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    """``rows`` with the images under both mirror planes of D2h, each position once."""
    out: list[tuple[str, float, float]] = []
    for s, x, y in rows:
        for sx in (1, -1):
            for sy in (1, -1):
                p = (s, sx * x, sy * y)
                if not any(abs(p[1] - q[1]) + abs(p[2] - q[2]) < 1e-6 for q in out):
                    out.append(p)
    return out


def tcne() -> Atoms:
    return planar(mirrored([("C", 0.68, 0.0), ("C", 1.42, 1.22), ("N", 2.02, 2.21)]))


def benzoquinone() -> Atoms:
    return planar(
        mirrored([("C", 1.44, 0.0), ("O", 2.66, 0.0), ("C", 0.67, 1.27), ("H", 1.26, 2.18)])
    )


def tetrathiafulvalene() -> Atoms:
    return planar(
        mirrored([("C", 0.68, 0.0), ("S", 1.60, 1.49), ("C", 3.24, 0.67), ("H", 4.07, 1.36)])
    )


def tmpd() -> Atoms:
    rows = [
        ("C", 1.42, 0.0),
        ("C", 0.69, 1.20),
        ("H", 1.22, 2.14),
        ("N", 2.82, 0.0),
        ("C", 3.54, 1.25),
    ]
    out = planar(mirrored(rows))
    for x, y in [(3.54, 1.25), (3.54, -1.25), (-3.54, 1.25), (-3.54, -1.25)]:
        c, n = np.array([x, y, 0.0]), np.array([np.sign(x) * 2.82, 0.0, 0.0])
        away = unit(c - n)
        u, v = frame(away)
        for k in range(3):
            t = 2 * np.pi * k / 3 + 0.3
            out.append(("H", c + 1.09 * (0.334 * away + 0.943 * (np.cos(t) * u + np.sin(t) * v))))
    return out


BUILDERS = {
    "hexaaqua": hexaaqua,
    "hexaammine": hexaammine,
    "pentaammine_pyridine": pentaammine_pyridine,
    "tris_ethylenediamine": tris_ethylenediamine,
    "tris_bipyridine": tris_bipyridine,
    "metallocene": metallocene,
    "tcne": tcne,
    "benzoquinone": benzoquinone,
    "tetrathiafulvalene": tetrathiafulvalene,
    "tmpd": tmpd,
}
OCTAHEDRAL = {
    "hexaaqua",
    "hexaammine",
    "pentaammine_pyridine",
    "tris_ethylenediamine",
    "tris_bipyridine",
}


def pair(entry: dict) -> Atoms:
    kind, *arguments = entry["build"]
    atoms = BUILDERS[kind](*arguments)
    if kind in OCTAHEDRAL:
        # The threefold axis (that of the chelate propeller) on z; the pyridine away from the
        # other molecule.
        axis = unit(np.array([1.0, 1.0, 1.0]))
        if kind == "pentaammine_pyridine":
            axis = unit(np.array([1.0, 1.0, -1.0]))
        if kind.startswith("tris"):
            axis = unit(np.array([1.0, -1.0, 1.0]))
        z = np.array([0.0, 0.0, 1.0])
        turn = rotation(np.cross(axis, z), np.arccos(np.clip(axis @ z, -1, 1)))
        atoms = [(s, turn @ p) for s, p in atoms]
    r = entry["distance"]
    second = [(s, np.array([0.0, 0.0, r]) - p) for s, p in atoms]
    return atoms + second


def main() -> None:
    here = Path(__file__).resolve().parent
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    for entry in json.loads((here / "pairs.json").read_text(encoding="utf-8"))["pairs"]:
        atoms = pair(entry)
        x = np.array([p for _, p in atoms])
        d = np.linalg.norm(x[:, None] - x[None], axis=2) + 9 * np.eye(len(x))
        half = len(atoms) // 2
        lines = [str(len(atoms)), entry["name"]]
        lines += [f"{s:2s} {p[0]:12.6f} {p[1]:12.6f} {p[2]:12.6f}" for s, p in atoms]
        (target / f"{entry['name']}.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(
            f"{entry['name']:14s} {half:3d} atoms each, nearest atoms {d.min():.2f} within, "
            f"{d[:half, half:].min():.2f} between"
        )


if __name__ == "__main__":
    main()
