"""Check the contraction of the report of run_mapper (the script of the page) on its own.

Usage: python tools/kinetics/check_page_contraction.py

``Contraction`` and ``rcmcAt`` are cut out of ``mapper_report_script.rs`` and run by Node.js on
reversible networks made here (seeded): clusters whose states change into each other fast and
into other clusters slowly, and random ones. The same quantities are computed here with NumPy
from their definitions, not by the elimination: for the set S of the eliminated states and the
kept states T,

    C = -K_SS^-1 K_ST,  B = -K_TS K_SS^-1,  M = 1 + B C,
    p_T = (p0_T + B p0_S) / (1^T M),  p_S = C p_T,  rates (K_TT + K_TS C) / (1^T M).

Checked: the populations, the shares of the superstates (their columns sum to one), the rates
between them, detailed balance of the contracted rates, and that a clear separation of the time
scales gives back the clusters and the populations of ``expm(K t) p0``.

This file is part of mopt-rs.
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "crates/mopt-rs/src/cli/mapper_report_script.rs"

DRIVER = """
var cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(cases.map(function (c) {
  return c.times.map(function (t) {
    var r = rcmcAt(c.n, Float64Array.from(c.w), Float64Array.from(c.p0), [t]), s = r.last.superstates();
    return { p: Array.from(r.populations[0]), order: r.last.order, kept: s.kept, of: Array.from(s.of),
             share: Array.from(s.share), rates: s.rates };
  });
})));
"""


def functions() -> str:
    """The two functions of the page as they stand in the source."""
    text = SCRIPT.read_text(encoding="utf-8")
    out = []
    for name in ("Contraction", "rcmcAt"):
        start = text.index(f"function {name}(")
        depth = 0
        for k in range(text.index("{", start), len(text)):
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            if depth == 0:
                out.append(text[start : k + 1])
                break
    return "\n".join(out)


def reversible(rng: np.random.Generator, cluster: list[int], fast: float, slow: float) -> tuple:
    """The rates ``w[i, j]`` (from j to i) of a reversible network and its Boltzmann weights."""
    n = len(cluster)
    pi = np.exp(-rng.uniform(0.0, 6.0, n))
    w = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            same = cluster[i] == cluster[j]
            if same or j == i - 1 or rng.random() < 0.3:
                flux = (fast if same else slow) * 10.0 ** rng.uniform(-0.5, 0.5)
                flux *= min(pi[i], pi[j])
                w[i, j], w[j, i] = flux / pi[j], flux / pi[i]
    return w, pi / pi.sum()


def main() -> int:
    """Run the page's functions and the definitions on the same networks."""
    rng = np.random.default_rng(20261222)
    cases, facts = [], []
    for k in range(24):
        clear = k % 2 == 0
        n = int(rng.integers(4, 26))
        count = max(2, n // 5)
        cluster = sorted(
            int(c) for c in np.append(np.arange(count), rng.integers(0, count, n - count))
        )
        w, pi = reversible(rng, cluster, 1e9 if clear else 1e3, 1e-3 if clear else 10.0)
        p0 = np.zeros(n)
        p0[int(rng.integers(n))] = 1.0
        times = [1.0] if clear else [1e-4, 1e-2, 1.0, 1e3]
        cases.append({"n": n, "w": w.ravel().tolist(), "p0": p0.tolist(), "times": times})
        facts.append((clear, cluster, w, pi, p0, times))
    done = subprocess.run(
        ["node", "-e", functions() + DRIVER],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    worst = dict.fromkeys(["populations", "shares", "rates", "balance", "separated"], 0.0)
    bad = []
    contracted = 0
    for (clear, cluster, w, pi, p0, times), answers in zip(
        facts, json.loads(done.stdout), strict=True
    ):
        n = len(p0)
        k = w - np.diag(w.sum(axis=0))
        for t, got in zip(times, answers, strict=True):
            s, keep = got["order"], got["kept"]
            contracted += len(s)
            kss = k[np.ix_(s, s)]
            c = -np.linalg.solve(kss, k[np.ix_(s, keep)])
            b = -np.linalg.solve(kss.T, k[np.ix_(keep, s)].T).T
            weight = 1.0 + (b @ c).sum(axis=0)
            p = np.zeros(n)
            p[keep] = (p0[keep] + b @ p0[s]) / weight
            p[s] = c @ p[keep]
            worst["populations"] = max(worst["populations"], np.abs(p - got["p"]).max())
            if abs(sum(got["p"]) - 1.0) > 1e-9:
                bad.append(f"the populations sum to {sum(got['p'])}")
            for row, state in enumerate(s):
                a = keep.index(got["of"][state])
                worst["shares"] = max(
                    worst["shares"],
                    abs(b[a, row] - got["share"][state]),
                    b[:, row].max() - b[a, row],
                )
            rates = (k[np.ix_(keep, keep)] + k[np.ix_(keep, s)] @ c) / weight
            for a, i, r in got["rates"]:
                want = rates[keep.index(i), keep.index(a)]
                worst["rates"] = max(worst["rates"], abs(r / want - 1.0))
            table = {(a, i): r for a, i, r in got["rates"]}
            mass = pi[keep] * weight
            for (a, i), r in table.items():
                back = table.get((i, a))
                if back is None:
                    bad.append("a rate between superstates has no reverse")
                    continue
                f, g = r * mass[keep.index(a)], back * mass[keep.index(i)]
                worst["balance"] = max(worst["balance"], abs(f / g - 1.0))
            if clear:
                groups = {}
                for i in range(n):
                    groups.setdefault(got["of"][i], set()).add(cluster[i])
                if len(groups) != len(set(cluster)) or any(len(g) > 1 for g in groups.values()):
                    bad.append(f"the superstates {got['of']} are not the clusters {cluster}")
                root = np.sqrt(pi)
                lam, v = np.linalg.eigh((k * root[None, :]) / root[:, None])
                exact = root * (v @ (np.exp(np.minimum(lam, 0.0) * t) * (v.T @ (p0 / root))))
                worst["separated"] = max(worst["separated"], np.abs(exact - got["p"]).max())
    limits = {
        "populations": 1e-9,
        "shares": 1e-9,
        "rates": 1e-6,
        "balance": 1e-6,
        "separated": 5e-3,
    }
    for name, limit in limits.items():
        print(f"{name}: largest difference {worst[name]:.1e} (limit {limit:.0e})")
        if worst[name] > limit:
            bad.append(name)
    print(f"{len(cases)} networks, {contracted} eliminated states")
    for line in bad[:20]:
        print("WRONG", line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
