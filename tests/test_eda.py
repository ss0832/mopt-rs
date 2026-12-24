"""The energy decomposition from Python (``mopt_rs.eda``).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mopt_rs import eda

SYMBOLS = ["O", "H", "H", "O", "H", "H"]
DIMER = np.array(
    [
        [-1.551007, -0.114520, 0.0],
        [-1.934259, 0.762503, 0.0],
        [-0.599677, 0.040712, 0.0],
        [1.350625, 0.111469, 0.0],
        [1.680398, -0.373741, -0.758561],
        [1.680398, -0.373741, 0.758561],
    ]
)


def test_a_structure_and_a_path() -> None:
    one = eda.decompose(SYMBOLS, DIMER, [[0, 1, 2], [3, 4, 5]])
    s = one["structures"][0]
    assert sum(s["parts"].values()) == pytest.approx(s["interaction"], abs=1e-10)
    assert sum(s["strain"]) + s["interaction"] == pytest.approx(s["relative_energy"], abs=1e-12)
    assert sum(s["states"]["relaxed"].values()) == pytest.approx(s["energy"], abs=1e-9)
    # The second molecule taken away: the interaction goes, the distortion stays.
    apart = DIMER.copy()
    apart[3:, 0] += 1.5
    path = eda.decompose(SYMBOLS, [DIMER, apart], reference="none")
    first, second = path["structures"]
    assert abs(second["interaction"]) < 0.5 * abs(first["interaction"])
    assert first["strain"] == [] and first["relative_energy"] is None
    assert [f["atoms"] for f in path["fragments"]] == [[0, 1, 2], [3, 4, 5]]


def test_the_command(tmp_path: Path) -> None:
    file = tmp_path / "w2.xyz"
    rows = (f"{s} {x} {y} {z}" for s, (x, y, z) in zip(SYMBOLS, DIMER, strict=True))
    file.write_text("6\n\n" + "\n".join(rows) + "\n", encoding="utf-8")
    run = eda.run_edamain([str(file), "-os", "gxtb"], console=False, base=tmp_path)[0]
    assert (Path(run["directory"]) / "eda.csv").is_file()


def test_wrong_input_is_refused() -> None:
    with pytest.raises(ValueError, match="shape"):
        eda.decompose(SYMBOLS, DIMER[:4])
    with pytest.raises(Exception, match="in no fragment"):
        eda.decompose(SYMBOLS, DIMER, [[0, 1, 2], [3, 4]])
