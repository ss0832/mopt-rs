"""PySCF with restricted open-shell (ROHF / ROKS) and generalized (GHF / GKS) wavefunctions.

MultiOptPy: `Calculator/pyscf_calculation_tools.py` (restricted and unrestricted only).

This file is part of mopt-py (the Python interface of mopt-rs).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mopt_rs import _core
from mopt_rs.calculators import CalculatorOptions, create
from mopt_rs.calculators.base import Structure

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pyscf") is None, reason="PySCF not installed"
)

ANG = _core.ANGSTROM_TO_BOHR
WATER = np.array([[0.0, 0.0, 0.119], [0.0, 0.763, -0.477], [0.0, -0.763, -0.477]]) * ANG


def pyscf(method: str = "hf", **extra: Any) -> Any:
    return create("pyscf", CalculatorOptions(method=method, basis="sto-3g", extra=extra))


def radical(distance: float = 1.83) -> Structure:
    return Structure.build(["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, distance]], multiplicity=2)


def numerical_gradient(calc: Any, structure: Structure, dof: int, step: float = 1e-3) -> float:
    up = calc.evaluate_structure(structure.displaced(dof, step)).energy
    down = calc.evaluate_structure(structure.displaced(dof, -step)).energy
    return float((up - down) / (2.0 * step))


def test_restricted_open_shell() -> None:
    ro = pyscf(reference="ro")
    u = pyscf()
    assert "reference: restricted" in ro.describe()
    ev = ro.evaluate_structure(radical())
    # The restricted open-shell energy lies above the unrestricted one, and no <S^2> is
    # reported for it (it is that of the spin state by construction).
    assert ev.energy > u.evaluate_structure(radical()).energy - 1e-10
    assert ev.spin_square is None
    assert u.evaluate_structure(radical()).spin_square == pytest.approx(0.75, abs=0.02)
    # The analytic gradient is the slope of the energy.
    assert ev.gradient[1, 2] == pytest.approx(numerical_gradient(ro, radical(), 5), abs=2e-6)
    # A closed shell is plain RHF with it.
    closed = Structure.build(["O", "H", "H"], WATER)
    assert ro.evaluate_structure(closed).energy == pytest.approx(
        u.evaluate_structure(closed).energy, abs=1e-8
    )
    # One set of orbitals, filled to different levels by the two spins.
    orbitals = ro.orbitals(radical())
    assert orbitals is not None and len(orbitals["sets"]) == 2
    alpha, beta = orbitals["sets"]
    assert np.array_equal(alpha["coefficients"], beta["coefficients"])
    assert (alpha["occupations"].sum(), beta["occupations"].sum()) == (5.0, 4.0)
    # The Hessian comes from differences of the gradients.
    hessian = ro.evaluate_structure(radical(), need_hessian=True).hessian
    assert hessian is not None and hessian.shape == (6, 6)
    assert np.allclose(hessian, hessian.T, atol=1e-6)
    assert hessian[5, 5] > 0.1


def test_restricted_open_shell_kohn_sham() -> None:
    # The default grid: on a coarse one the analytic gradient, which leaves out the
    # response of the grid, and the slope of the energy differ by more.
    ro = pyscf("lda,vwn", reference="roks")
    ev = ro.evaluate_structure(radical())
    assert ev.gradient[1, 2] == pytest.approx(numerical_gradient(ro, radical(), 5), abs=5e-5)
    # The two forces cancel up to what the integration grid leaves.
    assert ev.gradient[0, 2] == pytest.approx(-ev.gradient[1, 2], abs=1e-5)


def test_generalized_hartree_fock() -> None:
    g = pyscf(reference="g")
    r = pyscf()
    assert "reference: generalized" in g.describe()
    closed = Structure.build(["O", "H", "H"], WATER)
    ev = g.evaluate_structure(closed)
    exact = r.evaluate_structure(closed)
    # For a closed shell the generalized solution is the restricted one; the gradient
    # comes from differences of the energy.
    assert ev.energy == pytest.approx(exact.energy, abs=1e-8)
    assert np.allclose(ev.gradient, exact.gradient, atol=2e-5)
    assert ev.spin_square == pytest.approx(0.0, abs=1e-6)
    # An open shell is at least as low as the unrestricted solution.
    open_shell = g.evaluate_structure(radical())
    assert open_shell.energy < r.evaluate_structure(radical()).energy + 1e-7
    assert open_shell.spin_square is not None
    # Spin orbitals that mix the spins are not handed out as sets of one spin.
    assert g.orbitals(closed) is None


def test_generalized_kohn_sham() -> None:
    hydrogen = Structure.build(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
    g = pyscf("lda,vwn", reference="gks", collinear="ncol", grid_level=1)
    r = pyscf("lda,vwn", grid_level=1)
    ev = g.evaluate_structure(hydrogen)
    exact = r.evaluate_structure(hydrogen)
    assert ev.energy == pytest.approx(exact.energy, abs=1e-6)
    assert np.allclose(ev.gradient, exact.gradient, atol=5e-5)


def test_what_does_not_go_together() -> None:
    with pytest.raises(ValueError, match="contradict"):
        create(
            "pyscf",
            CalculatorOptions(
                method="hf", basis="sto-3g", unrestricted=True, extra={"reference": "ro"}
            ),
        )
    with pytest.raises(ValueError, match="reference"):
        pyscf(reference="multi")
    with pytest.raises(ValueError, match="collinear"):
        pyscf(reference="g", collinear="sideways")
    excited = Structure.build(
        ["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.83]], multiplicity=2, excited_state=1
    )
    with pytest.raises(Exception, match="excited states"):
        pyscf(reference="ro").evaluate_structure(excited)


def test_optimization_from_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "oh.xyz").write_text("2\n\nO 0.0 0.0 0.0\nH 0.0 0.0 1.10\n")
    arguments = ["oh.xyz", "-func", "hf", "-bs", "sto-3g", "-spin", "2", "-opt", "rsirfo_bfgs"]
    lengths = {}
    for reference in ("ro", "g"):
        code = _core.run_cli("optmain", [*arguments, "-calc_opt", f"reference={reference}"])
        assert code == 0, reference
        newest = max(tmp_path.rglob("oh_optimized.xyz"), key=lambda p: p.stat().st_mtime)
        z = [float(line.split()[3]) for line in newest.read_text().splitlines()[2:]]
        lengths[reference] = abs(z[1] - z[0])
        log = (newest.parent / "mopt.log").read_text()
        assert f"reference: {'restricted' if reference == 'ro' else 'generalized'}" in log
        # <S^2> is shown at every iteration for the generalized wavefunction only.
        assert ("<S**2>" in log) == (reference == "g")
    # Both find the minimum of the minimal-basis radical near 1.0 Angstrom.
    for value in lengths.values():
        assert 0.9 < value < 1.15, lengths


def in_solvent(kind: str, solvent: Any, **extra: Any) -> Any:
    return create(
        "pyscf",
        CalculatorOptions(method="hf", basis="sto-3g", solvation=(kind, solvent), extra=extra),
    )


def test_cpcm_is_the_c_pcm_of_pyscf() -> None:
    """``-cpcm`` was ignored up to 2.5.0, so that the energy was that of the gas phase."""
    from pyscf import gto

    mol = gto.M(
        atom=[(z, tuple(x)) for z, x in zip("OHH", WATER, strict=True)],
        unit="Bohr",
        basis="sto-3g",
        verbose=0,
    )
    direct = mol.RHF().PCM()
    direct.with_solvent.method, direct.with_solvent.eps = "C-PCM", 78.355
    water = Structure.build(["O", "H", "H"], WATER)
    named = in_solvent("cpcm", "Water")
    assert "C-PCM of PySCF, dielectric constant 78.355" in named.describe()
    ev = named.evaluate_structure(water)
    assert ev.energy == pytest.approx(direct.kernel(), abs=1e-8)
    assert in_solvent("cpcm", "78.355").evaluate_structure(water).energy == pytest.approx(
        ev.energy, abs=1e-9
    )
    gas = pyscf().evaluate_structure(water).energy
    assert ev.energy < gas - 1e-3
    # Nothing is screened in the vacuum.
    assert in_solvent("cpcm", 1.0).evaluate_structure(water).energy == pytest.approx(gas, abs=1e-8)
    # The force of the solvent is in the gradient, for a radical too.
    assert ev.gradient[1, 1] == pytest.approx(numerical_gradient(named, water, 4), abs=3e-6)
    slope = numerical_gradient(named, radical(), 5)
    assert named.evaluate_structure(radical()).gradient[1, 2] == pytest.approx(slope, abs=3e-6)


@pytest.mark.parametrize(
    ("kind", "solvent", "extra", "why"),
    [
        ("alpb", "water", {}, "no such model"),
        ("cpcm", "watr", {}, "water"),
        ("cpcm", 0.5, {}, "at least 1"),
        ("cpcm", "water", {"apply": "ddCOSMO"}, "one of them"),
        ("cpcm", "water", {"reference": "g"}, "generalized"),
    ],
)
def test_a_solvent_that_cannot_be_is_refused(
    kind: str, solvent: Any, extra: dict[str, Any], why: str
) -> None:
    with pytest.raises(ValueError, match=why):
        in_solvent(kind, solvent, **extra)


@pytest.mark.parametrize("model", ["cpcm", "apply"])
def test_excited_states_in_a_solvent_are_refused(model: str) -> None:
    calc = in_solvent("cpcm", "water") if model == "cpcm" else pyscf(apply="PCM")
    water = Structure.build(["O", "H", "H"], WATER, excited_state=1)
    with pytest.raises(Exception, match="does not belong to the energy"):
        calc.evaluate_structure(water)


def test_texts_and_files_are_not_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PySCF evaluates numbers of a basis set and the molecule of a checkpoint file as Python."""
    import json

    import h5py

    from mopt_rs.calculators.pyscf_guard import is_data

    monkeypatch.chdir(tmp_path)
    water = Structure.build(["O", "H", "H"], WATER)
    code = "__import__('pathlib').Path('taken').touch()"
    basis = f"H S\n 1.0 {code}\n"
    (tmp_path / "own.bas").write_text(basis, encoding="utf-8")
    for given in (basis, "own.bas"):
        with pytest.raises(Exception, match="taken|parse"):
            create("pyscf", CalculatorOptions(method="hf", basis=given)).evaluate_structure(water)
    # A guess from a file that PySCF wrote is taken; one with code in it is not read.
    first = pyscf(**{"scf.chkfile": "own.chk"}).evaluate_structure(water)
    again = pyscf(**{"scf.chkfile": "own.chk", "scf.init_guess": "chkfile"})
    assert again.evaluate_structure(water).energy == pytest.approx(first.energy, abs=1e-8)
    for stored in (code, json.dumps({"atom": code, "basis": "{}"})):
        with h5py.File("evil.chk", "w") as file:
            file["mol"] = stored
        evil = pyscf(**{"scf.chkfile": "evil.chk", "scf.init_guess": "chkfile"})
        with pytest.raises(Exception, match="more than data"):
            evil.evaluate_structure(water)
    assert not (tmp_path / "taken").exists()
    # The configuration file of the directory is PySCF's own; the log says that it is run.
    assert "caution" not in pyscf().describe()
    (tmp_path / ".pyscf_conf.py").write_text("", encoding="utf-8")
    assert "PySCF runs the file .pyscf_conf.py" in pyscf().describe()
    assert is_data("{'H': [[0, [3.4, -0.15]]], 'x': array([1.0, np.float64(2.0)])}")
    for text in (
        "a",
        "f(1)",
        "array.x",
        "[x for x in (1,)]",
        "(1).real",
        "array(1, dtype=int)",
        "np.load('x')",
    ):
        assert not is_data(text), text


def test_transitions_of_restricted_and_unrestricted_references_agree() -> None:
    """The states of a closed shell are among those of its unrestricted reference (which has the
    triplets too), with the same transition dipoles and the same changes of the populations."""
    water = Structure.build(["O", "H", "H"], WATER)
    restricted = pyscf().transitions(water, 3)
    options = CalculatorOptions(method="hf", basis="sto-3g", unrestricted=True)
    both = create("pyscf", options).transitions(water, 8)
    assert restricted is not None and both is not None and len(restricted) == 3
    assert both[0]["excitation"] < restricted[0]["excitation"] - 1e-3  # a triplet
    for one in restricted:
        assert abs(float(np.sum(one["population_change"]))) < 1e-9
        assert abs(float(np.sum(one["transition_population"]))) < 1e-9
        nearest = [t for t in both if abs(t["excitation"] - one["excitation"]) < 1e-5]
        assert nearest, one["excitation"]
        other = max(nearest, key=lambda t: float(np.linalg.norm(t["transition_dipole"])))
        size = np.linalg.norm(one["transition_dipole"])
        assert abs(np.linalg.norm(other["transition_dipole"]) - size) < 1e-3
        assert np.allclose(one["population_change"], other["population_change"], atol=1e-3)
        assert np.allclose(one["dipole_change"], other["dipole_change"], atol=1e-3)
    assert pyscf(reference="g").transitions(water, 1) is None
