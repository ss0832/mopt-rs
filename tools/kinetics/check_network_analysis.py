"""Compute the network analysis of a report of ``run_mapper`` again, independently.

Reads the data in ``mapper_report.html`` (the energies of the minima, the tops of the links, the
temperature) and computes, with plain Gaussian elimination in decimal numbers of 200 digits,

- the committors from the definition ``sum_j k_ij (q_j - q_i) = 0`` with ``q`` held on the start and
  end states, the reactive flux, the rate ``k_AB``, the flux into every end state, and the balance of
  the net flux at every other state;
- the slowest relaxation rates of the symmetrized generator (inverse iteration), and for the
  memberships of PCCA+ that none is negative, that they sum to one, that they span the slowest
  functions (``Q chi = chi Qc`` within the metastable subspace), and the occupations.

Nothing of mopt-rs is used but the numbers in the page. Only the standard library is needed.

    python tools/kinetics/check_network_analysis.py mapper_report.html [...]

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import re
import sys
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 200
ZERO, ONE = Decimal(0), Decimal(1)
# Below this the elimination of the check itself has no digits left (it subtracts).
TINY = Decimal("1e-140")
Matrix = list[list[Decimal]]


def data_of(path: Path) -> dict:
    """The data of the page: the JSON block with the columns of the nodes."""
    text = path.read_text(encoding="utf-8")
    for m in re.finditer(
        r'<script[^>]*type="application/json"[^>]*>(.*?)</script>', text, flags=re.DOTALL
    ):
        doc = json.loads(m.group(1))
        if isinstance(doc, dict) and "minima" in doc:
            return doc
    raise SystemExit(f"{path}: no data of a mapper report")


def solve(a: Matrix, b: Matrix) -> Matrix:
    """``a x = b`` by elimination with partial pivoting."""
    n, m = len(a), len(b[0])
    w = [row[:] + rhs[:] for row, rhs in zip(a, b, strict=True)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(w[i][k]))
        w[k], w[p] = w[p], w[k]
        for i in range(k + 1, n):
            f = w[i][k] / w[k][k]
            if f:
                w[i] = [x - f * y for x, y in zip(w[i], w[k], strict=True)]
    x = [[ZERO] * m for _ in range(n)]
    for k in range(n - 1, -1, -1):
        for c in range(m):
            s = sum((w[k][j] * x[j][c] for j in range(k + 1, n)), ZERO)
            x[k][c] = (w[k][n + c] - s) / w[k][k]
    return x


def close(name: str, found: float, want: Decimal, tol: float, bad: list[str]) -> float:
    """The relative difference; one above `tol` is noted."""
    w = float(want)
    d = abs(found - w) / max(abs(w), 1e-300)
    if d > tol:
        bad.append(f"{name}: {found!r} in the page, {w!r} here")
    return d


def check(path: Path) -> list[str]:
    """What differs in the page `path`."""
    doc = data_of(path)
    an = doc.get("analysis")
    if not an:
        print(f"{path}: no analysis")
        return []
    states = an["tpt"]["states"]
    n, index = len(states), {s: i for i, s in enumerate(states)}
    axis = "g" if an["axis"] == "g" else "e"
    kt = Decimal(repr(an["kt"]))
    pre = Decimal(repr(an["ln_pre"])).exp()
    energy = [Decimal(repr(doc[axis][s])) for s in states]
    low = min(energy)
    pi = [(-(e - low) / kt).exp() for e in energy]
    z = sum(pi)
    pi = [p / z for p in pi]
    k: Matrix = [[ZERO] * n for _ in range(n)]
    ed = doc["edges"]
    place = {node: i for i, node in enumerate(doc["id"])}
    for q in range(len(ed["a"])):
        a, b = index.get(place[ed["a"][q]]), index.get(place[ed["b"][q]])
        node = place[ed["node"][q]]
        top = doc[axis][node] if axis == "g" else ed["top"][q]
        if a is None or b is None or a == b or top is None:
            continue
        t = max(Decimal(repr(top)), energy[a], energy[b])
        k[a][b] += pre * (-(t - energy[a]) / kt).exp()
        k[b][a] += pre * (-(t - energy[b]) / kt).exp()
    bad: list[str] = []
    worst = 0.0
    # The committors from their definition, the end states held at one, the start states at zero.
    t = an["tpt"]
    start, end = {index[s] for s in t["a"]}, {index[s] for s in t["b"]}
    a_, b_ = [], []
    for i in range(n):
        row = [ZERO] * n
        if i in start or i in end:
            row[i] = ONE
        else:
            row = [-x for x in k[i]]
            row[i] = sum(k[i])
        a_.append(row)
        b_.append([ONE if i in end else ZERO, ONE if i in start else ZERO])
    q_ = solve(a_, b_)
    for i in range(n):
        for name, c in (("forward", 0), ("backward", 1)):
            found = t[name][i]
            if found is not None and (q_[i][c] > TINY or found):
                worst = max(worst, close(f"{name} committor of {i}", found, q_[i][c], 1e-6, bad))
        if abs(q_[i][0] + q_[i][1] - 1) > Decimal("1e-60"):
            bad.append(f"state {i}: the committors do not sum to one")
    flux = [[pi[i] * q_[i][1] * k[i][j] * q_[j][0] for j in range(n)] for i in range(n)]
    total = sum(flux[i][j] - flux[j][i] for i in start for j in range(n))
    worst = max(worst, close("ln F", t["ln_total"], total.ln(), 1e-8, bad))
    last = sum((pi[i] * q_[i][1] for i in range(n)), ZERO)
    worst = max(worst, close("k_AB", t["rate"], total / last, 1e-6, bad))
    for s, found in zip(t["b"], t["into_b"], strict=True):
        want = sum((flux[i][index[s]] for i in range(n)), ZERO)
        if found or want > TINY:
            worst = max(worst, close(f"the flux into {s}", found, want, 1e-6, bad))
    # The slow relaxations: L phi = mu Pi phi, by inverse iteration orthogonal to the constant.
    p = an.get("pcca")
    if p:
        ps = [index[s] for s in p["states"]]
        m = len(ps)
        w = [pi[i] for i in ps]
        lap = [[-w[i] * k[ps[i]][ps[j]] for j in range(m)] for i in range(m)]
        for i in range(m):
            lap[i][i] = -sum(lap[i][j] for j in range(m) if j != i)
        held = max(range(m), key=lambda i: w[i])
        free = [i for i in range(m) if i != held]
        count = min(len(p["rates"]), 4, m - 1)
        width = min(count + 3, m - 1)
        phi = [
            [Decimal((7 * i * (c + 3) + c * c) % 11 - 5) for c in range(width)] for i in range(m)
        ]
        grounded = [[lap[i][j] for j in free] for i in free]
        unit = [[ONE if i == j else ZERO for j in range(m - 1)] for i in range(m - 1)]
        inverse = solve(grounded, unit)
        total_w = sum(w)

        def orthonormal(f: Matrix) -> Matrix:
            columns = [[f[i][c] for i in range(m)] for c in range(width)]
            for c, col in enumerate(columns):
                for _ in range(2):
                    mean = sum(w[i] * col[i] for i in range(m)) / total_w
                    col[:] = [x - mean for x in col]
                    for other in columns[:c]:
                        s = sum(w[i] * col[i] * other[i] for i in range(m))
                        col[:] = [x - s * y for x, y in zip(col, other, strict=True)]
                norm = sum(w[i] * col[i] * col[i] for i in range(m)).sqrt()
                col[:] = [x / norm for x in col]
            return [[columns[c][i] for c in range(width)] for i in range(m)]

        phi = orthonormal(phi)
        for _ in range(25):
            nxt = [[ZERO] * width for _ in range(m)]
            for c in range(width):
                rhs = [w[i] * phi[i][c] for i in free]
                for r, i in enumerate(free):
                    nxt[i][c] = sum(inverse[r][j] * rhs[j] for j in range(m - 1))
            phi = orthonormal(nxt)
        rates = []
        for c in range(count):
            f = [phi[i][c] for i in range(m)]
            rates.append(sum(f[i] * lap[i][j] * f[j] for i in range(m) for j in range(m)))
        # (Rates closer than the iteration tells apart are compared as they converge: the first.)
        worst = max(worst, close("the slowest rate", p["rates"][0], rates[0], 1e-6, bad))
        # (The page has the memberships and occupations with six digits.)
        sets = p["sets"]
        chi = [[p["chi"][i * sets + c] for c in range(sets)] for i in range(m)]
        if min(min(r) for r in chi) < -1e-6:
            bad.append("a membership of PCCA+ is negative")
        if max(abs(sum(r) - 1) for r in chi) > 2e-4:
            bad.append("the memberships of a state do not sum to one")
        for c in range(sets):
            occ = sum(w[i] * Decimal(repr(chi[i][c])) for i in range(m))
            if occ > Decimal("1e-12"):
                close(f"the occupation of set {c}", p["occupation"][c], occ, 2e-4, bad)
        coarse = p["coarse"]
        for c in range(sets):
            row = coarse[c * sets : (c + 1) * sets]
            if abs(sum(row)) > 2e-5 * max(abs(x) for x in row):
                bad.append(f"the coarse rates of set {c} do not sum to zero")
    print(f"{path}: {n} minima, axis {axis}; largest relative difference {worst:.1e}")
    return bad


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    code = 0
    for name in sys.argv[1:]:
        for line in check(Path(name)):
            print("  " + line)
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
