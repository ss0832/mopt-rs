"""Psi4 (MultiOptPy's former default engine; mopt-rs defaults to PySCF).

MultiOptPy: `Calculator/psi4_calculation_tools.py`.

This file is part of mopt-py (the Python interface of mopt-rs).
Copyright (C) 2023-2026 ss0832
SPDX-License-Identifier: GPL-3.0-or-later
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mopt_rs.calculators.base import (
    ATOMIC_UNITS,
    Capabilities,
    Engine,
    EngineResult,
    SpinConvention,
    Structure,
)
from mopt_rs.calculators.program_options import ProgramSetup
from mopt_rs.calculators.stability import StabilityReport

__all__ = ["Psi4Engine"]

# MultiOptPy's -grid levels as (radial, spherical) points.
_GRIDS = {1: (50, 194), 2: (75, 302), 3: (99, 590), 4: (150, 770)}


class Psi4Engine(Engine):
    """Psi4 energies, gradients, and Hessians; ``options`` go to ``psi4.set_options`` (any
    Psi4 option: ``pcm``, ``perturb_h`` / ``perturb_dipole`` for an external field, ...);
    ``setup`` hooks get the Psi4 molecule."""

    units = ATOMIC_UNITS
    program = "psi4"
    citations = ("D. G. A. Smith et al., J. Chem. Phys. 2020, 152, 184108 (Psi4 1.4)",)
    capabilities = Capabilities(analytic_hessian=True)

    def __init__(
        self,
        method: str = "b3lyp",
        basis: str = "def2-svp",
        *,
        unrestricted: bool = False,
        grid_level: int | None = None,
        threads: int | None = None,
        memory: str | None = None,
        options: dict[str, Any] | None = None,
        setup: ProgramSetup | None = None,
    ) -> None:
        if grid_level is not None and grid_level not in _GRIDS:
            raise ValueError(
                f"psi4: grid level {grid_level} is not one of {', '.join(map(str, _GRIDS))}"
            )
        self.method = method
        self.basis = basis
        self.unrestricted = unrestricted
        self.grid_level = grid_level
        self.threads = threads
        self.memory = memory
        self.options = dict(options or {})
        self.setup = setup or ProgramSetup()
        self.name = f"psi4:{method}/{basis}"
        self._stability_next = False

    def check_stability(self, structure: Structure, external: str) -> StabilityReport | None:
        """Psi4 tests its own solution: the evaluation is repeated with
        ``stability_analysis follow`` for unrestricted references (it goes on from a stabler
        solution where it finds one) and ``check`` for restricted ones (Psi4 reports an
        instability, also towards UHF, in its output, and does not follow it)."""
        self._stability_next = True
        return StabilityReport(
            True,
            [
                "SCF stability: Psi4 tests its solution in the repeated evaluation "
                "(stability_analysis follow for UHF/UKS, check for RHF/RKS)"
            ],
        )

    def _molecule(self, structure: Structure) -> tuple[Any, str]:
        """The Psi4 molecule of ``structure`` (options set) and the SCF reference."""
        import psi4

        state = structure.state
        lines = [f"{state.charge} {state.spin_as(SpinConvention.MULTIPLICITY)}"]
        lines += [
            f"{s} {x:.12f} {y:.12f} {z:.12f}"
            for s, (x, y, z) in zip(structure.symbols, structure.positions_bohr, strict=True)
        ]
        lines += ["units bohr", "no_com", "no_reorient", "symmetry c1"]
        psi4.core.be_quiet()
        if self.threads is not None:
            psi4.set_num_threads(self.threads)
        if self.memory is not None:
            psi4.set_memory(self.memory)
        mol = self.setup.run(psi4.geometry("\n".join(lines)))
        open_shell = state.unpaired_electrons > 0 or self.unrestricted
        dft = self.method.lower() not in ("hf", "scf")
        reference = ("uks" if dft else "uhf") if open_shell else ("rks" if dft else "rhf")
        return mol, reference

    def orbitals(self, structure: Structure) -> dict[str, Any] | None:
        """The SCF orbitals of ``structure`` (one set for RHF/RKS with occupations 2, an alpha
        and a beta set otherwise), the overlap of the basis, the atom of every basis function
        (``BasisSet.function_to_center``) and the nuclear charges less the electrons of
        effective core potentials (``Molecule.Z``)."""
        import psi4

        mol, reference = self._molecule(structure)
        opts: dict[str, Any] = {"basis": self.basis, "reference": reference}
        if self.grid_level in _GRIDS:
            r, s = _GRIDS[self.grid_level]
            opts.update({"dft_radial_points": r, "dft_spherical_points": s})
        opts.update(self.options)
        psi4.set_options(opts)
        _, wfn = psi4.energy(self.method, molecule=mol, return_wfn=True)
        overlap = np.asarray(wfn.S())
        basis = wfn.basisset()
        atom_of_ao = [int(basis.function_to_center(i)) for i in range(basis.nbf())]
        electrons = [float(mol.Z(a)) for a in range(mol.natom())]

        def one(c: Any, e: Any, filled: int, weight: float) -> dict[str, Any]:
            coefficients = np.asarray(c)
            m = coefficients.shape[1]
            return {
                "coefficients": coefficients,
                "energies": np.asarray(e),
                "occupations": np.array([weight if k < filled else 0.0 for k in range(m)]),
            }

        if reference in ("rhf", "rks"):
            sets = [one(wfn.Ca(), wfn.epsilon_a(), wfn.nalpha(), 2.0)]
        else:
            sets = [
                one(wfn.Ca(), wfn.epsilon_a(), wfn.nalpha(), 1.0),
                one(wfn.Cb(), wfn.epsilon_b(), wfn.nbeta(), 1.0),
            ]
        psi4.core.clean()
        return {
            "overlap": overlap,
            "sets": sets,
            "atom_of_ao": atom_of_ao,
            "reference_electrons": electrons,
        }

    def compute(self, structure: Structure, hessian: bool) -> EngineResult:
        import psi4

        state = structure.state
        lines = [f"{state.charge} {state.spin_as(SpinConvention.MULTIPLICITY)}"]
        lines += [
            f"{s} {x:.12f} {y:.12f} {z:.12f}"
            for s, (x, y, z) in zip(structure.symbols, structure.positions_bohr, strict=True)
        ]
        lines += ["units bohr", "no_com", "no_reorient", "symmetry c1"]
        psi4.core.be_quiet()
        if self.threads is not None:
            psi4.set_num_threads(self.threads)
        if self.memory is not None:
            psi4.set_memory(self.memory)
        mol = self.setup.run(psi4.geometry("\n".join(lines)))
        open_shell = state.unpaired_electrons > 0 or self.unrestricted
        dft = self.method.lower() not in ("hf", "scf")
        reference = ("uks" if dft else "uhf") if open_shell else ("rks" if dft else "rhf")
        opts: dict[str, Any] = {"basis": self.basis, "reference": reference}
        if self.grid_level in _GRIDS:
            r, s = _GRIDS[self.grid_level]
            opts.update({"dft_radial_points": r, "dft_spherical_points": s})
        if self._stability_next:
            self._stability_next = False
            opts["stability_analysis"] = "follow" if reference in ("uhf", "uks") else "check"
        opts.update(self.options)
        psi4.set_options(opts)
        grad, wfn = psi4.gradient(self.method, molecule=mol, return_wfn=True)
        energy = float(wfn.energy())
        h = None
        if hessian:
            h = np.asarray(psi4.hessian(self.method, molecule=mol, ref_gradient=grad))
        psi4.core.clean()
        return EngineResult(energy, gradient=np.asarray(grad), hessian=h)
