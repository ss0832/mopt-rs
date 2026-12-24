# Third-party material and provenance

mopt-rs is distributed under GPL-3.0-or-later,
Copyright (C) 2023-2026 ss0832. This directory records where its scientific parameters and
algorithms come from and the licenses of its dependencies.

- [DISPERSION_AND_PARAMETERS.md](DISPERSION_AND_PARAMETERS.md): sources of every compiled-in
  parameter table (force fields, dispersion models, model Hessians).
- [GXTB.md](GXTB.md): the g-xTB 2.0.1 parameters (from axtb 0.2.0, which read them from the
  g-xTB 2.0.1 release binary), the permission of the g-xTB authors that axtb quotes, and the
  tables that come from dftd4, mctc-lib, multicharge, and tblite.
- [GEODESIC_INTERPOLATE.md](GEODESIC_INTERPOLATE.md): the program whose algorithm the geodesic
  interpolation follows, and its licence (MIT).
- [PYDMF.md](PYDMF.md): the program whose definitions the flat-bottom elastic network
  model follows, and its licence (MIT).
- [TWO_STRUCTURE_SEARCHES.md](TWO_STRUCTURE_SEARCHES.md): the publications behind the
  searches of `ieipmain` and the string methods of `nebmain` (iEIP, dimer, spring pair, 2PSHS,
  ADDF, growing Newton trajectory, growing and freezing string, DS-AFIR, local minimax).
- [MOLECULAR_DYNAMICS.md](MOLECULAR_DYNAMICS.md): the publications behind the integrators,
  thermostats, barostats, and constraints of the molecular dynamics.
- [CHEMISTRY_LAYER.md](CHEMISTRY_LAYER.md): what the chemistry layer (`crates/mopt-chem`:
  SMILES, perception, 3D structures, UFF, structure edits) ports from mmff-rs 0.2.9 and follows
  from chematic 0.4.29, the UFF parameters of RDKit, and their licences (MIT, BSD-3-Clause).
- [ALGORITHMS_PROVENANCE.md](ALGORITHMS_PROVENANCE.md): the publications behind the implemented
  methods, area by area, and the places where the repository cites them.
- [RUST_CRATES_LICENSES.md](RUST_CRATES_LICENSES.md): licenses of the Rust dependencies `faer`,
  `rayon`, `libm`, `ctrlc`, `pyo3`.

Reference implementations used only for testing (MultiOptPy 1.21.2 and ASE) are run from a
separate Python environment by the scripts in `tools/golden/`; no code from them is included in
mopt-rs. The inputs of the quick start in `examples/quickstart/` are the example files of
`test/` of MultiOptPy 1.21.2 (GPL-3.0-or-later, by the author of mopt-rs), unchanged; see the
README there.
