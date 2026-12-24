"""Excited states of g-xTB through the package ``gxtb-rs-python`` (``-os gxtb_rs -es N``).

The engine of the profile ``gxtb_rs``: the ASE calculator of the wheel for the ground state,
and its linear response (TD-g-xTB) or its mixed-reference spin-flip states (MRSF-g-xTB) for
the electronic states of ``-es N``. The built-in g-xTB of mopt-rs (``-os gxtb``) has no
excited states; this is the way to them.

``-calc_opt`` keys (the keywords ``td_method``, ``td_states``, ``td_tolerance`` of the wheel's
calculator, and a few of its functions):

========================== =================================================================
``td_method=tda``          the Tamm-Dancoff approximation (the default), or ``rpa`` (the full
                           response), on the ground state of the molecule's charge and
                           multiplicity; or ``mrsf`` (mixed-reference spin-flip TDA)
``td_spin=singlet``        the states of a closed shell with ``tda`` or ``rpa``: ``singlet``
                           (the default) or ``triplet``. An open shell has one kind of state
``td_states=N``            states that are computed (default and at least ``N + 2`` for the
                           state ``N``)
``td_tolerance=X``         the residual the states are converged to (default: the wheel's)
``mrsf_kernel=covariant``  the kernel of MRSF: ``covariant`` (the default) or ``exchange``
``mrsf_coupling=mrsf``     ``mrsf`` (the published one, the default) or ``ci``
``ionic_shells=1``         the diffuse shells per atom of the ionic-core models
``ionic_exponent=0.12``    the largest exponent of the shells (1/Bohr^2); the next are it divided
                           by ``ionic_ratio`` (3.0 in the package)
``ionic_max_l=1``          the highest angular momentum of the shells
``ionic_cutoff=X``         the metric cutoff of the added directions (the package's without it)
``ionic_multiplicity=N``   ``ionic``: the multiplicity of the ion (default: the lower one)
========================== =================================================================

What the state ``N`` is:

- ``tda`` and ``rpa``: ``0`` is the ground state, ``N >= 1`` the ``N``-th excited state of the
  chosen kind above it. The energy is that of the ground state plus the excitation energy.
  As in every linear response the ground state takes no part in it: a crossing of the first
  excited state with the ground state is not a conical intersection there.
- ``extended-tda`` and ``extended-rpa``: the self-consistent states of the augmented space (the
  parent's basis and even-tempered diffuse shells on the ionic core, with explicit electron
  repulsion). ``0`` is the ground state of that model, *not* the ground state of ``-os gxtb_rs``
  without the option (its energy differs a little), ``N >= 1`` the ``N``-th excited state above
  it. Singlets of a closed shell, spin-preserving states of an open one.
- ``ionic``: absorption from the parent into the diffuse orbitals of the frozen ion
  (parent-orthogonal): ``0`` is the ground state, ``N`` the ``N``-th attachment. A root must be
  isolated (non-degenerate) for a gradient.
- ``mrsf``: every state comes from the triplet (``M_s = 1``) reference. A molecule of
  multiplicity 1 has the singlets ``S0, S1, ...`` (``-es 0`` is ``S0``, which is *not* the
  ground state of ``-os gxtb_rs`` without the option), one of multiplicity 3 the triplets
  ``T0, T1, ...``. ``S0`` and ``S1`` come from one reference, so their crossing is a conical
  intersection (``-es 0 -mf opt_meci``), and so do a singlet and a triplet (``-mf opt_mesx
  0 3``). Other multiplicities have no such states.

Periodic cells: energy, forces, stress, and (without a k-point grid) the Hessian are the
analytic ones of the wheel (3D cells; slabs and chains within its limits, which it names).
``-calc_opt kpts=2,2,2`` is a Gamma-centred grid of k-points (closed shells); with it the
Hessian comes from differences of the forces. Excited states in a 3D cell are those of the
Gamma point (``tda``, ``rpa``; the wheel gives their energies only): the gradient of the
excitation energy is a central difference (``6 N`` calculations of the states), and neither
``mrsf`` nor a k-point grid has them.

Energies, gradients, and Hessians of molecules are the analytic ones of the wheel. Where it has no
Hessian of a state (it refuses near degenerate roots, higher triplets of a closed shell, and
others), the Hessian comes from differences of the gradients, which the run log says.

Following a state (``-es_follow``) uses what the wheel hands out of a state: its leading
single excitations, those with an amplitude of at least 0.1 and at most six of them
(``dominant``), with the orbitals of its Molden file. States are so compared by their
leading parts; a state whose leading parts make up less than half of it is refused. Closed
shells with ``tda`` or ``rpa`` only. The Mulliken-Hush coupling of ``etmain`` needs every
amplitude of a state: it is given where the leading excitations are the whole of the states
(``transitions``), and not otherwise.

What the package cannot do yet is not refused beforehand: it is asked first, and where it
refuses (``NotImplementedError``, ``ValueError``) the differences named above take its place or
its reason is the error. A package that can do more is used without a change here: Hessians with
k-points, gradients and Hessians of the excited states of a cell, spin-flip states of a cell, and
the complete amplitudes of the states (a report with ``amplitudes``, an array of a row per state
and a column per excitation ``(i, a)`` at ``i * n_virtual + a``).

g-xTB is fitted to ground states: its excitation energies are qualitative (the wheel's
documentation says the same), and MRSF-g-xTB is marked experimental there.

MultiOptPy: no counterpart (new in mopt-rs).

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

import dataclasses
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from mopt_rs.calculators.ase import AseEngine
from mopt_rs.calculators.base import (
    BOHR_TO_ANGSTROM,
    HARTREE_TO_EV,
    NOTES,
    CalculatorError,
    EngineResult,
    Structure,
)

__all__ = ["GxtbRsEngine", "read_molden_orbitals"]

FloatArray = npt.NDArray[np.float64]

ENGINE_KEYS = (
    "td_method",
    "td_spin",
    "td_states",
    "td_tolerance",
    "mrsf_kernel",
    "mrsf_coupling",
    "ionic_shells",
    "ionic_exponent",
    "ionic_ratio",
    "ionic_max_l",
    "ionic_cutoff",
    "ionic_multiplicity",
)
"""The ``-calc_opt`` keys of :class:`GxtbRsEngine`."""

METHODS = ("tda", "rpa", "mrsf", "extended-tda", "extended-rpa", "ionic")
SPINS = ("singlet", "triplet")

COMPLETE_PART = 1.0 - 1e-6
"""Excitations that make up this part of a state are taken for the whole of it."""

LEADING_PART = 0.5
"""The least part of a state (the sum of its squared amplitudes) that its leading single
excitations must make up for the state to be followed."""

CELL_STEP_BOHR = 1e-3
"""The displacement of the central differences of an excitation energy in a cell."""

_DIPOLE = {"eangstrom": 1.0 / BOHR_TO_ANGSTROM, "ebohr": 1.0}
"""The units of a transition dipole, in e Bohr."""

_ENERGY = {"ev": 1.0, "hartree": HARTREE_TO_EV, "eh": HARTREE_TO_EV}
_GRADIENT = {
    "ev/angstrom": 1.0,
    "hartree/bohr": HARTREE_TO_EV / BOHR_TO_ANGSTROM,
    "eh/bohr": HARTREE_TO_EV / BOHR_TO_ANGSTROM,
}
_HESSIAN = {
    "ev/angstrom^2": 1.0,
    "hartree/bohr^2": HARTREE_TO_EV / BOHR_TO_ANGSTROM**2,
    "eh/bohr^2": HARTREE_TO_EV / BOHR_TO_ANGSTROM**2,
}


def _unit(report: Mapping[str, Any], key: str, known: Mapping[str, float]) -> float:
    """The factor that brings ``report[key]`` to the units of ``known`` (eV and Angstrom, e Bohr
    for dipoles): from the entry
    ``ase_units`` of the report (the atomic units of the wheel's own functions without
    one)."""
    units = report.get("ase_units")
    unit = units.get(key) if isinstance(units, Mapping) else None
    if unit is None:
        return next(f for name, f in known.items() if name.startswith(("hartree", "ebohr")))
    factor = known.get(str(unit).replace(" ", "").lower())
    if factor is None:
        raise CalculatorError(f"gxtb_rs: '{key}' in {unit}, which is not understood")
    return factor


def amplitudes_of(
    report: Mapping[str, Any], state: int, occupied: int, empty: int
) -> tuple[FloatArray, float]:
    """The amplitudes of ``state`` (from 0), of length one over the excitations ``(i, a)`` at
    ``i * empty + a``, and the part of the state they were before (1: the whole). From the
    ``amplitudes`` of the report where it has them, else from its leading excitations."""
    size = occupied * empty
    vector = np.zeros(size)
    every = report.get("amplitudes")
    if every is not None:
        full = np.asarray(every, dtype=np.float64)
        if full.ndim == 2 and full.shape[1] == size and state < full.shape[0]:
            vector = full[state].copy()
            norm = float(np.sqrt(np.sum(vector**2)))
            return (vector / norm if norm > 0.0 else vector), 1.0
    for one in report["dominant"][state]:
        i, a = int(one["from"]), int(one["to"]) - occupied
        vector[i * empty + a] = float(one["amplitude"])
    part = float(np.sum(vector**2))
    return (vector / np.sqrt(part) if part > 0.0 else vector), part


def molden_atoms(text: str) -> npt.NDArray[np.int64]:
    """The atom (from 0) of every basis function of a Molden file of spherical functions, in the
    order of its orbitals."""
    functions = {"s": 1, "p": 3, "d": 5, "f": 7, "g": 9, "sp": 4}
    atoms: list[int] = []
    atom = -1
    inside = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("["):
            inside = line.upper().startswith("[GTO]")
            continue
        if not inside or not line:
            continue
        parts = line.split()
        if parts[0].lower() in functions:
            atoms.extend([atom] * functions[parts[0].lower()])
        elif len(parts) == 2 and parts[1] == "0" and parts[0].isdigit():
            atom = int(parts[0]) - 1
    return np.asarray(atoms, dtype=np.int64)


def read_molden_orbitals(text: str) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The orbitals of a Molden file with one set of orbitals: the coefficients (a column per
    orbital, a row per basis function of the file), the orbital energies (Hartree), and the
    occupations. The columns are in the order of the file."""
    energies: list[float] = []
    occupations: list[float] = []
    columns: list[list[tuple[int, float]]] = []
    inside = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("["):
            inside = line.upper().startswith("[MO]")
            continue
        if not inside or not line:
            continue
        head, equals, value = line.partition("=")
        if equals:
            name = head.strip().lower()
            if name == "sym":
                columns.append([])
            elif name == "ene":
                energies.append(float(value))
            elif name == "occup":
                occupations.append(float(value))
            elif name == "spin" and value.strip().lower() != "alpha":
                raise ValueError("a Molden file of separate alpha and beta orbitals")
            continue
        index, coefficient = line.split()
        columns[-1].append((int(index) - 1, float(coefficient.replace("D", "E"))))
    n = len(columns)
    if n == 0 or len(energies) != n or len(occupations) != n:
        raise ValueError("no orbitals in the Molden file")
    size = 1 + max((i for column in columns for i, _ in column), default=-1)
    c = np.zeros((size, n))
    for k, column in enumerate(columns):
        for i, amplitude in column:
            c[i, k] = amplitude
    return c, np.asarray(energies), np.asarray(occupations)


def k_grid(value: Any) -> tuple[int, int, int] | None:
    """The k-point grid ``value``: three numbers, ``2,2,2`` or ``2x2x2``, or one number for
    all directions; ``None`` for no grid."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().strip("()[]").lower().replace("x", ",")
        items: list[Any] = [part for part in text.split(",") if part.strip()]
    elif isinstance(value, (list, tuple, np.ndarray)):
        items = list(value)
    else:
        items = [value]
    try:
        numbers = [int(part) for part in items]
    except (TypeError, ValueError):
        numbers = []
    if len(numbers) == 1:
        numbers = numbers * 3
    if len(numbers) != 3 or min(numbers) < 1:
        raise ValueError(f"gxtb_rs: kpts={value} (three numbers from 1, for example kpts=2,2,2)")
    a, b, c = numbers
    return (a, b, c)


class GxtbRsEngine(AseEngine):
    """The engine of ``-os gxtb_rs``: see the module for the states and their options."""

    def __init__(
        self,
        calculator: Any,
        *,
        kwargs: Mapping[str, Any] | None = None,
        td_method: str = "tda",
        td_spin: str = "singlet",
        td_states: int | str | None = None,
        td_tolerance: float | str | None = None,
        mrsf_kernel: str | None = None,
        mrsf_coupling: str | None = None,
        ionic_shells: int | str = 1,
        ionic_exponent: float | str = 0.12,
        ionic_ratio: float | str | None = None,
        ionic_max_l: int | str = 1,
        ionic_cutoff: float | str | None = None,
        ionic_multiplicity: int | str | None = None,
        **rest: Any,
    ) -> None:
        settings = dict(kwargs or {})
        if settings.get("excited_state") is not None:
            raise ValueError(
                "gxtb_rs: the electronic state is chosen with -es N (optmain, freqmain, ...), "
                "not with -calc_opt excited_state"
            )
        self.kpts = k_grid(settings.get("kpts"))
        if self.kpts is not None:
            settings["kpts"] = self.kpts
        self.td_method = str(td_method).strip().lower()
        if self.td_method not in METHODS:
            raise ValueError(f"gxtb_rs: td_method={td_method} (known: {', '.join(METHODS)})")
        self.td_spin = str(td_spin).strip().lower()
        if self.td_spin not in SPINS:
            raise ValueError(f"gxtb_rs: td_spin={td_spin} (known: {', '.join(SPINS)})")
        if self.td_method == "mrsf" and self.td_spin != "singlet":
            raise ValueError(
                "gxtb_rs: with td_method=mrsf the multiplicity of the molecule chooses singlets "
                "(1) or triplets (3), not td_spin"
            )
        self.td_states = None if td_states is None else int(td_states)
        if self.td_states is not None and self.td_states < 1:
            raise ValueError(f"gxtb_rs: td_states={td_states} (at least one state)")
        self.td_tolerance = None if td_tolerance is None else float(td_tolerance)
        self.mrsf_kernel = mrsf_kernel
        self.mrsf_coupling = mrsf_coupling
        if (mrsf_kernel or mrsf_coupling) and self.td_method != "mrsf":
            raise ValueError("gxtb_rs: mrsf_kernel and mrsf_coupling need td_method=mrsf")
        self._ionic: dict[str, Any] = {
            "shells": int(ionic_shells),
            "largest_exponent": float(ionic_exponent),
            "max_l": int(ionic_max_l),
        }
        if ionic_ratio is not None:
            self._ionic["ratio"] = float(ionic_ratio)
        if ionic_cutoff is not None:
            self._ionic["metric_cutoff"] = float(ionic_cutoff)
        self._ion_multiplicity = None if ionic_multiplicity is None else int(ionic_multiplicity)
        if self.td_method in ("extended-tda", "extended-rpa", "ionic"):
            if self.td_spin != "singlet":
                raise ValueError(f"gxtb_rs: td_method={self.td_method} has no td_spin")
        elif ionic_multiplicity is not None:
            raise ValueError("gxtb_rs: ionic_multiplicity needs td_method=ionic")
        super().__init__(calculator, kwargs=settings, **rest)
        self._given = frozenset(settings)
        self.capabilities = dataclasses.replace(self.capabilities, excited_states=True)
        self._said: set[str] = set()
        self._energies_of: tuple[Any, list[float]] | None = None
        self._cell_energies: tuple[Any, list[float]] | None = None
        self._core_cache: tuple[Any, tuple[float, list[float]]] | None = None
        # Why the package refused the states of a cell (asked once).
        self._cell_refused: str | None = None

    def describe(self) -> str:
        if self.td_method == "mrsf":
            states = "states of -es N: MRSF-TDA of the triplet reference"
        elif self.td_method == "ionic":
            states = "states of -es N: attachments of the frozen ionic core"
        elif self.td_method.startswith("extended"):
            states = f"states of -es N: {self.td_method} in the augmented space of the ionic core"
        else:
            kind = "" if self.td_spin == "singlet" else "triplet "
            states = f"states of -es N: {kind}TD-g-xTB ({self.td_method.upper()})"
        grid = ""
        if self._has_grid():
            assert self.kpts is not None
            grid = f"; k-points {self.kpts[0]}x{self.kpts[1]}x{self.kpts[2]} in a cell"
        return f"{super().describe()}; {states}{grid}"

    def _has_grid(self) -> bool:
        return self.kpts is not None and max(self.kpts) > 1

    # The state a calculation is for.

    def _uses_response(self, structure: Structure) -> bool:
        """Whether the state of ``structure`` is one of the response (every state with
        ``mrsf``, the excited ones otherwise)."""
        if self.td_method == "mrsf" or self.td_method.startswith("extended"):
            return True
        return structure.excited_state > 0

    def _say_once(self, text: str) -> None:
        if text and text not in self._said:
            self._said.add(text)
            self._pending_notes.append(f"{self.name}: {text}")

    def _prepare(self, structure: Structure) -> tuple[Any, Any]:
        """The ASE atoms and calculator of ``structure``."""
        atoms = self.atoms(structure)
        calc = self.calculator(structure.state)
        atoms.calc = calc
        return atoms, calc

    def _check_converged(self, report: Mapping[str, Any], what: str) -> None:
        if report.get("converged") is False:
            said = "; ".join(
                str(m) for m in (report.get("messages") or report.get("warnings") or ())
            )
            raise CalculatorError(
                f"{self.name}: {what} did not converge" + (f": {said}" if said else "")
            )
        for line in report.get("warnings") or ():
            self._say_once(str(line))

    # The ionic-core models.

    def _native(self, structure: Structure) -> tuple[Any, Any, dict[str, Any], Any]:
        """The atomic numbers, positions (Bohr) and settings of ``structure`` for the native
        functions, and its calculator."""
        from gxtb_rs import gxtb_native

        if structure.is_periodic:
            raise CalculatorError(f"{self.name}: td_method={self.td_method} is for molecules")
        _, calc = self._prepare(structure)
        settings: dict[str, Any] = {
            "charge": structure.state.charge,
            "uhf": structure.state.unpaired_electrons,
            "params": getattr(calc, "params", None),
            **{
                k: getattr(calc, k, None)
                for k in (
                    "scf_max_cycles",
                    "scf_energy_tol",
                    "scf_density_tol",
                    "scf_residual_tol",
                    "mixer",
                    "etemp",
                )
            },
            **self._ionic,
        }
        return gxtb_native, np.asarray(structure.numbers), settings, calc

    def _core_states(self, structure: Structure, count: int) -> tuple[float, list[float]]:
        """The ground energy of the model (Hartree) and its excitation energies (Hartree); cached
        for the last structure."""
        key = (dataclasses.replace(structure, excited_state=0).key(), self.td_method)
        if self._core_cache is not None and self._core_cache[0] == key:
            kept_ground, kept = self._core_cache[1]
            if len(kept) >= count or not kept:
                return kept_ground, kept
        native, numbers, settings, _ = self._native(structure)
        if self.td_method == "ionic":
            report: dict[str, Any] = native.ionic_parent_excitations(
                numbers,
                structure.positions_bohr,
                n_states=count,
                ion_multiplicity=self._ion_multiplicity,
                **settings,
            )
            atoms, _ = self._prepare(dataclasses.replace(structure, excited_state=0))
            energies = report["excitation_energies_hartree"]
            ground = float(atoms.get_potential_energy(apply_constraint=False)) / HARTREE_TO_EV
        else:
            report = native.extended_excitations(
                numbers,
                structure.positions_bohr,
                n_states=count,
                method=self.td_method.removeprefix("extended-"),
                **settings,
            )
            energies = report["excitation_energies_hartree"]
            ground = float(report["ground_energy_hartree"])
        self._check_converged(report, f"the {self.td_method} states")
        found = [float(e) for e in np.asarray(energies).ravel()]
        self._core_cache = (key, (ground, found))
        return ground, found

    def _compute_core(
        self, structure: Structure, gradient: bool, hessian: bool
    ) -> tuple[float, Any, Any]:
        """A state of the ionic-core models (energy in eV, forces in eV/Angstrom, Hessian in
        eV/Angstrom^2)."""
        state = structure.excited_state
        ionic = self.td_method == "ionic"
        if ionic and state == 0:
            raise CalculatorError(f"{self.name}: the ground state has no ionic-core energy")
        # The energy is that of the derivative functions also where no derivative is asked for:
        # those of the excitation functions differ from them by about 3e-6 Hartree.
        native, numbers, settings, _ = self._native(structure)
        root = None if state == 0 else state - 1
        if ionic:
            settings["ion_multiplicity"] = self._ion_multiplicity
            settings["parent_orthogonal"] = True
            method = {}
            first, second = native.ionic_energy_gradient, native.ionic_energy_hessian
            names = ("final_energy_hartree", "final_gradient_eh_per_bohr", "final_hessian")
            settings["root"] = root
        else:
            method = {"method": self.td_method.removeprefix("extended-")}
            first, second = native.extended_energy_gradient, native.extended_energy_hessian
            names = ("total_energy_hartree", "total_gradient_eh_per_bohr", "total_hessian")
            settings["root"] = root
        prefix = "ground" if root is None else names[0].split("_")[0]
        energy_key = "ground_energy_hartree" if root is None else names[0]
        gradient_key = f"{prefix}_gradient_eh_per_bohr" if root is None else names[1]
        hessian_key = "ground_hessian_eh_per_bohr2" if root is None else f"{names[2]}_eh_per_bohr2"
        h = None
        if hessian:
            try:
                derived = second(numbers, structure.positions_bohr, **method, **settings)
                h = np.asarray(derived[hessian_key]) * HARTREE_TO_EV / BOHR_TO_ANGSTROM**2
            except CalculatorError:
                raise
            except Exception as error:  # noqa: BLE001 - the package refuses in several ways
                self._refused_hessian(error)
                h = None
        try:
            report = first(numbers, structure.positions_bohr, **method, **settings)
        except ValueError as error:
            # A degenerate root has no gradient, but an energy.
            if gradient or hessian or "nondegenerate" not in str(error):
                raise
            ground, energies = self._core_states(structure, self._count(state))
            if not 0 < state <= len(energies):
                raise
            return (ground + energies[state - 1]) * HARTREE_TO_EV, None, None
        self._check_converged(report, f"the {self.td_method} gradient")
        forces = None
        if gradient:
            slope = np.asarray(report[gradient_key], dtype=np.float64).reshape(-1, 3)
            forces = -slope * HARTREE_TO_EV / BOHR_TO_ANGSTROM
        return float(report[energy_key]) * HARTREE_TO_EV, forces, h

    # Linear response of a cell at the Gamma point (energies only).

    def _cell_response(self, structure: Structure, count: int) -> list[float]:
        """The excitation energies of a cell in Hartree."""
        from gxtb_rs import gxtb_native

        key = (dataclasses.replace(structure, excited_state=0).key(), count)
        if self._cell_energies is not None and self._cell_energies[0] == key:
            return self._cell_energies[1]
        if not all(structure.pbc) or self._has_grid():
            reason = f" ({self._cell_refused})" if self._cell_refused else ""
            raise CalculatorError(
                f"{self.name}: the excited states of a cell are those of the Gamma point of a 3D "
                f"cell (no kpts){reason}"
            )
        _, calc = self._prepare(structure)
        if getattr(calc, "solvent", None) or getattr(calc, "efield", None) is not None:
            raise CalculatorError(
                f"{self.name}: no solvent or electric field with the excited states of a cell"
            )
        numbers = np.asarray(structure.numbers)
        report: dict[str, Any] = gxtb_native.excitations(
            numbers,
            structure.positions_bohr,
            charge=structure.state.charge,
            uhf=structure.state.unpaired_electrons,
            params=getattr(calc, "params", None),
            n_states=count,
            method=self.td_method,
            triplets=self.td_spin == "triplet",
            tolerance=self.td_tolerance,
            cell=np.asarray(structure.cell_bohr),
            **{
                k: getattr(calc, k, None)
                for k in (
                    "scf_max_cycles",
                    "scf_energy_tol",
                    "scf_density_tol",
                    "scf_residual_tol",
                    "mixer",
                    "etemp",
                )
            },
        )
        self._check_converged(report, f"TD-g-xTB ({self.td_method.upper()}) of the cell")
        energies = [float(e) for e in np.asarray(report["energies"]).ravel()]
        self._cell_energies = (key, energies)
        return energies

    def _compute_cell_response(
        self, structure: Structure, gradient: bool
    ) -> tuple[float, Any, Any]:
        """The state of a cell: the energy of the ground state and the excitation energy, the
        forces of the ground state and central differences of the excitation energy."""
        state = structure.excited_state
        count = self._count(state)
        energies = self._cell_response(structure, count)
        if state > len(energies):
            raise CalculatorError(
                f"{self.name}: -es {state}, but the cell has {len(energies)} excited states of "
                "this kind"
            )
        atoms, _ = self._prepare(structure)
        # Forces and energy of the same calculation.
        forces = np.asarray(atoms.get_forces(apply_constraint=False)) if gradient else None
        ground = float(atoms.get_potential_energy(apply_constraint=False))
        energy = ground + energies[state - 1] * HARTREE_TO_EV
        if forces is None:
            return energy, None, None
        self._say_once(
            "the gradient of an excited state in a cell is the forces of the ground state and "
            f"central differences of the excitation energy (step {CELL_STEP_BOHR:g} Bohr, "
            f"{6 * structure.n_atoms} calculations of the states per structure)"
        )
        slope = np.zeros((structure.n_atoms, 3))
        for atom in range(structure.n_atoms):
            for axis in range(3):
                dof = 3 * atom + axis
                values = [
                    self._cell_response(structure.displaced(dof, sign * CELL_STEP_BOHR), count)[
                        state - 1
                    ]
                    for sign in (1.0, -1.0)
                ]
                slope[atom, axis] = (values[0] - values[1]) / (2.0 * CELL_STEP_BOHR)
        self._cell_energies = None
        return energy, forces - slope * HARTREE_TO_EV / BOHR_TO_ANGSTROM, None

    def _cell_state(
        self, structure: Structure, gradient: bool, hessian: bool
    ) -> tuple[float, Any, Any]:
        """The state of a cell: through the package's own path for molecules first (a newer
        package may have it for cells), and where it refuses, energies of the Gamma point and
        differences."""
        if self._cell_refused is None:
            try:
                return self._compute_response(structure, gradient, hessian)
            except (NotImplementedError, ValueError) as error:
                self._cell_refused = str(error).splitlines()[0] if str(error) else "refused"
        return self._compute_cell_response(structure, gradient)

    # Linear response (tda, rpa).

    def _count(self, wanted: int) -> int:
        return max(self.td_states or 0, wanted + 2)

    def _response(
        self, structure: Structure, count: int, gradient: int | None, hessian: int | None
    ) -> dict[str, Any]:
        atoms, calc = self._prepare(structure)
        triplets = self.td_spin == "triplet"
        if triplets and structure.state.unpaired_electrons > 0:
            raise CalculatorError(
                f"{self.name}: td_spin=triplet is for closed shells (multiplicity "
                f"{structure.state.multiplicity} was given)"
            )
        report: dict[str, Any] = calc.get_excitations(
            atoms,
            n_states=count,
            method=self.td_method,
            triplets=triplets,
            tolerance=self.td_tolerance,
            gradient_state=gradient,
            hessian_state=hessian,
        )
        self._check_converged(report, f"TD-g-xTB ({self.td_method.upper()})")
        return report

    def _response_energies(self, report: Mapping[str, Any]) -> list[float]:
        """The excitation energies of a report, in eV."""
        factor = _unit(report, "energies", _ENERGY)
        return [float(e) * factor for e in np.asarray(report["energies"]).ravel()]

    def _compute_response(
        self, structure: Structure, gradient: bool, hessian: bool
    ) -> tuple[float, Any, Any]:
        state = structure.excited_state
        count = self._count(state)
        atoms, _ = self._prepare(structure)
        ground = float(atoms.get_potential_energy(apply_constraint=False))
        key = dataclasses.replace(structure, excited_state=0).key()
        if not (gradient or hessian) and self._energies_of is not None:
            kept_key, kept = self._energies_of
            if kept_key == key and len(kept) >= state:
                return ground + kept[state - 1], None, None
        h = None
        if hessian:
            try:
                report = self._response(structure, count, state, state)
                derived = report["excited_hessian"]
                if derived is None:
                    raise NotImplementedError("no Hessian returned")
                h = np.asarray(derived["total_hessian"]) * _unit(derived, "total_hessian", _HESSIAN)
            except CalculatorError:
                raise
            except Exception as error:  # noqa: BLE001 - the wheel refuses in several ways
                self._refused_hessian(error)
                h = None
                report = self._response(structure, count, state if gradient else None, None)
        else:
            report = self._response(structure, count, state if gradient else None, None)
        energies = self._response_energies(report)
        if state > len(energies):
            raise CalculatorError(
                f"{self.name}: -es {state}, but the molecule has {len(energies)} excited states "
                "of this kind"
            )
        self._energies_of = (key, energies)
        forces = None
        if gradient:
            derived = report["excited_gradient"]
            forces = -np.asarray(derived["total_gradient"], dtype=np.float64) * _unit(
                derived, "total_gradient", _GRADIENT
            )
        return ground + energies[state - 1], forces, h

    # Mixed-reference spin flip (mrsf).

    def _label(self, structure: Structure) -> str:
        unpaired = structure.state.unpaired_electrons
        if unpaired not in (0, 2):
            raise CalculatorError(
                f"{self.name}: td_method=mrsf has singlets and triplets, not multiplicity "
                f"{structure.state.multiplicity}"
            )
        return f"{'S' if unpaired == 0 else 'T'}{structure.excited_state}"

    def _spin_flip(self, structure: Structure, label: str, hessian: bool) -> dict[str, Any]:
        atoms, calc = self._prepare(structure)
        report: dict[str, Any] = calc.get_mrsf(
            atoms,
            n_states=self._count(structure.excited_state + 1),
            kernel=self.mrsf_kernel,
            coupling=self.mrsf_coupling,
            gradient_state=label,
            tolerance=self.td_tolerance,
            hessian_state=label if hessian else None,
        )
        self._check_converged(report, "MRSF-g-xTB")
        return report

    def _spin_flip_energies(self, report: Mapping[str, Any], channel: str) -> list[float]:
        """The energies of the states of ``channel`` in eV, lowest first."""
        derived = report["gradient"]
        reference = float(derived["energy"]) * _unit(derived, "energy", _ENERGY)
        reference -= float(derived["omega"]) * _unit(derived, "omega", _ENERGY)
        factor = _unit(report, "omega", _ENERGY)
        omega = np.asarray(report["omega"], dtype=np.float64).ravel() * factor
        wanted = "singlet" if channel == "S" else "triplet"
        rows = [
            (int(root), float(w))
            for kind, root, w in zip(report["channel"], report["root"], omega, strict=True)
            if str(kind) == wanted
        ]
        return [reference + w for _, w in sorted(rows)]

    def _compute_spin_flip(
        self, structure: Structure, gradient: bool, hessian: bool
    ) -> tuple[float, Any, Any]:
        label = self._label(structure)
        key = (dataclasses.replace(structure, excited_state=0).key(), label[0])
        if not (gradient or hessian) and self._energies_of is not None:
            kept_key, kept = self._energies_of
            if kept_key == key and len(kept) > structure.excited_state:
                return kept[structure.excited_state], None, None
        h = None
        if hessian:
            try:
                report = self._spin_flip(structure, label, hessian=True)
                derived = report["hessian"]
                if derived is None:
                    raise NotImplementedError("no Hessian returned")
                h = np.asarray(derived["hessian"]) * _unit(derived, "hessian", _HESSIAN)
                for line in derived.get("warnings") or ():
                    self._say_once(str(line))
            except CalculatorError:
                raise
            except Exception as error:  # noqa: BLE001 - the wheel refuses in several ways
                self._refused_hessian(error)
                h = None
                report = self._spin_flip(structure, label, hessian=False)
        else:
            report = self._spin_flip(structure, label, hessian=False)
        self._energies_of = (key, self._spin_flip_energies(report, label[0]))
        derived = report["gradient"]
        energy = float(derived["energy"]) * _unit(derived, "energy", _ENERGY)
        forces = -np.asarray(derived["gradient"], dtype=np.float64) * _unit(
            derived, "gradient", _GRADIENT
        )
        return energy, forces, h

    def _refused_hessian(self, error: Exception) -> None:
        """The wheel has no Hessian of this state: differences of its gradients, said once
        per reason; an error where an analytic Hessian was asked for."""
        reason = str(error).splitlines()[0] if str(error) else type(error).__name__
        if self._hessian_mode == "analytic":
            raise CalculatorError(
                f"{self.name}: no analytic Hessian of this state ({reason})"
            ) from error
        self._say_once(f"no analytic Hessian of this state ({reason}); differences of its forces")
        return None

    # What the engine is asked for.

    def _hessian(self, calc: Any, atoms: Any, structure: Structure) -> Any:
        """The Hessian of the wheel; with a k-point grid in a cell there is none, and it comes
        from differences of the forces (the route of molecules and of the Gamma point is
        kept)."""
        if structure.is_periodic and self._has_grid():
            try:
                route = self._fixed_route or self._routes[0]
                return self._read_hessian(route, calc, atoms)[0]
            except Exception as error:  # noqa: BLE001 - the package refuses in several ways
                reason = str(error).splitlines()[0] if str(error) else type(error).__name__
                if self._hessian_mode == "analytic":
                    raise CalculatorError(
                        f"{self.name}: no analytic Hessian with a k-point grid ({reason})"
                    ) from error
                self._say_once(
                    f"no analytic Hessian with a k-point grid ({reason}); differences of the "
                    "forces instead"
                )
                return None
        return super()._hessian(calc, atoms, structure)

    def compute(
        self,
        structure: Structure,
        hessian: bool,
        stress: bool = False,
        gradient: bool = True,
    ) -> EngineResult:
        try:
            return self._compute(structure, hessian, stress, gradient)
        except Exception as e:
            if "SCF did not converge" in str(e) and "mixer" not in self._given:
                raise CalculatorError(
                    f"{self.name}: {e}; -calc_opt mixer=gdm (direct minimization) often converges "
                    "where the mixing of the package does not"
                ) from e
            raise

    def _compute(
        self, structure: Structure, hessian: bool, stress: bool, gradient: bool
    ) -> EngineResult:
        if not self._uses_response(structure):
            if gradient or hessian or stress:
                return super().compute(structure, hessian, stress)
            atoms = self.atoms(structure)
            atoms.calc = self.calculator(structure.state)
            return EngineResult(float(atoms.get_potential_energy(apply_constraint=False)))
        if self.td_method == "mrsf":
            energy, forces, h = self._compute_spin_flip(structure, gradient, hessian)
        elif self.td_method in ("extended-tda", "extended-rpa", "ionic"):
            energy, forces, h = self._compute_core(structure, gradient, hessian)
        elif structure.is_periodic:
            energy, forces, h = self._cell_state(structure, gradient, hessian)
        else:
            energy, forces, h = self._compute_response(structure, gradient, hessian)
        extra: dict[str, Any] = {}
        if h is not None:
            h = 0.5 * (h + h.T)
            self._say_once("the Hessian of the state is the analytic one of the wheel")
        notes = self.take_notes()
        if notes:
            extra[NOTES] = notes
        return EngineResult(energy, forces=forces, hessian=h, extra=extra)

    def excitation_energies(self, structure: Structure) -> list[float] | None:
        """The excitation energies of the states of ``-es N`` (Hartree): with ``mrsf`` those
        of the channel of the molecule above its lowest state."""
        if self.td_method in ("extended-tda", "extended-rpa", "ionic"):
            return self._core_states(
                dataclasses.replace(structure, excited_state=0), max(self.td_states or 0, 5)
            )[1]
        if structure.is_periodic:
            return self._cell_excitations(dataclasses.replace(structure, excited_state=0))
        if self.td_method == "mrsf":
            lowest = dataclasses.replace(structure, excited_state=0)
            label = self._label(lowest)
            report = self._spin_flip(
                dataclasses.replace(lowest, excited_state=max(self.td_states or 0, 4)), label, False
            )
            energies = self._spin_flip_energies(report, label[0])
            return [(e - energies[0]) / HARTREE_TO_EV for e in energies[1:]]
        report = self._response(structure, max(self.td_states or 0, 5), None, None)
        return [e / HARTREE_TO_EV for e in self._response_energies(report)]

    def _cell_excitations(self, structure: Structure) -> list[float] | None:
        """The excitation energies of a cell in Hartree; ``None`` where the package has none."""
        count = max(self.td_states or 0, 5)
        if self.td_method == "mrsf":
            return None
        if self._cell_refused is None:
            try:
                report = self._response(structure, count, None, None)
                return [e / HARTREE_TO_EV for e in self._response_energies(report)]
            except (NotImplementedError, ValueError) as error:
                self._cell_refused = str(error).splitlines()[0] if str(error) else "refused"
        if not all(structure.pbc) or self._has_grid():
            return None
        return self._cell_response(structure, count)

    def cubic_contractions(
        self, structure: Structure, patterns: Any, triples: list[tuple[int, int, int]]
    ) -> Any:
        """The third derivatives of the wheel are those of the ground state."""
        if self._uses_response(structure):
            return None
        return super().cubic_contractions(structure, patterns, triples)

    def transitions(self, structure: Structure, count: int) -> list[dict[str, Any]] | None:
        """The transitions of the lowest ``count`` states (``etmain``) where the amplitudes the
        package hands out are the whole of the states; ``None`` otherwise. Closed-shell singlets
        (``tda``, ``rpa``); the populations are those of the Molden file's functions."""
        if (
            structure.is_periodic
            or self.td_method == "mrsf"
            or self.td_spin != "singlet"
            or self.td_method not in ("tda", "rpa")
            or structure.state.unpaired_electrons > 0
        ):
            return None
        report = self._response(structure, count, None, None)
        energies = np.asarray(self._response_energies(report)) / HARTREE_TO_EV
        states = min(count, energies.size)
        occupied, empty = int(report["n_occupied"]), int(report["n_virtual"])
        found = [amplitudes_of(report, k, occupied, empty) for k in range(states)]
        if not found or any(part < COMPLETE_PART for _, part in found):
            self._say_once(
                "the couplings of an electron transfer need every amplitude of a state: the "
                "package hands out the leading ones only"
            )
            return None
        atoms, calc = self._prepare(structure)
        with tempfile.TemporaryDirectory(prefix="mopt_gxtb_") as place:
            path = Path(place) / "orbitals.molden"
            calc.write_molden(str(path), atoms)
            text = path.read_text(encoding="utf-8")
        c, orbital_energies, _ = read_molden_orbitals(text)
        c = c[:, np.argsort(orbital_energies, kind="stable")]
        if c.shape[0] != c.shape[1] or c.shape[1] != occupied + empty:
            return None
        atom_of_ao = molden_atoms(text)
        if atom_of_ao.size != c.shape[0]:
            return None
        overlap = np.linalg.inv(c @ c.T)
        factor = _unit(report, "transition_dipoles", _DIPOLE)
        dipoles = np.asarray(report["transition_dipoles"], dtype=np.float64) * factor
        c_o, c_v = c[:, :occupied], c[:, occupied:]
        out = []
        for k, (vector, _) in enumerate(found):
            x = vector.reshape(occupied, empty)
            change = c_v @ (x.T @ x) @ c_v.T - c_o @ (x @ x.T) @ c_o.T
            populations = np.diag(change @ overlap)
            out.append(
                {
                    "excitation": float(energies[k]),
                    "transition_dipole": dipoles[k],
                    "population_change": np.bincount(
                        atom_of_ao, weights=populations, minlength=structure.n_atoms
                    ),
                }
            )
        return out

    def state_characters(self, structure: Structure, count: int) -> dict[str, Any] | None:
        """The lowest ``count`` states by their leading single excitations (see the module);
        ``None`` (said once) where there are none to compare: ``mrsf`` and open shells."""
        if self.state_reader is not None:
            return super().state_characters(structure, count)
        if (
            structure.is_periodic
            or self.td_method not in ("tda", "rpa")
            or structure.state.unpaired_electrons > 0
        ):
            what = (
                "MRSF"
                if self.td_method == "mrsf"
                else "the ionic core"
                if self.td_method not in ("tda", "rpa")
                else "an open shell"
            )
            self._say_once(
                f"the states of {'a cell' if structure.is_periodic else what}"
                " cannot be followed (the wheel hands out no amplitudes to compare)"
            )
            return None
        report = self._response(structure, count, None, None)
        energies = np.asarray(self._response_energies(report)) / HARTREE_TO_EV
        kept = min(count, energies.size)
        atoms, calc = self._prepare(structure)
        with tempfile.TemporaryDirectory(prefix="mopt_gxtb_") as place:
            path = Path(place) / "orbitals.molden"
            calc.write_molden(str(path), atoms)
            c, orbital_energies, occupations = read_molden_orbitals(
                path.read_text(encoding="utf-8")
            )
        # The excitations are counted over the orbitals in the order of their energies.
        order = np.argsort(orbital_energies, kind="stable")
        c = c[:, order]
        n, occupied = c.shape[1], int(report["n_occupied"])
        if c.shape[0] != n or occupied + int(report["n_virtual"]) != n:
            raise ValueError(
                f"{n} orbitals in {c.shape[0]} basis functions with {occupied} occupied and "
                f"{report['n_virtual']} empty ones in the response"
            )
        if np.any(np.abs(occupations[order][:occupied] - 2.0) > 1e-6):
            raise ValueError("fractional occupations: the states cannot be followed")
        # With C^T S C = 1 and every orbital, S^(1/2) C (the orbitals in Loewdin
        # orthogonalized functions) is the orthogonal factor of the polar decomposition of C.
        left, _, right = np.linalg.svd(c)
        amplitudes = np.zeros((occupied * (n - occupied), kept))
        for k in range(kept):
            amplitudes[:, k], part = amplitudes_of(report, k, occupied, n - occupied)
            if part < LEADING_PART:
                raise ValueError(
                    f"the leading single excitations of state {k + 1} make up {part:.2f} of it: "
                    "too little to follow it"
                )
        return {
            "orbitals": left @ right,
            "occupied": occupied,
            "energies": energies[:kept],
            "amplitudes": amplitudes,
        }
