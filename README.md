# mopt-rs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25033972.svg)](https://doi.org/10.5281/zenodo.25033972)

mopt-rs locates and characterizes the minima, saddle points and reaction paths of molecules
and periodic systems, maps reaction networks, and solves their kinetics. It is written in
Rust and runs as command-line programs, as a Python package (`mopt-py`, imported as
`mopt_rs`), and as an MCP server for agents.

> Status: `2.6.0`. Documentation: <https://mopt-rs.readthedocs.io/en/stable/>. The command-line
> options are listed in `docs/source/cli_reference.md`; what is known not to work is in
> `docs/source/open_issues.md`.

## What it does

- **Geometry optimization** (`optmain`): minima and saddle points of any order with
  quasi-Newton, rational-function and trust-region methods, conjugate gradients, FIRE and
  others, in Cartesian, redundant internal, delocalized internal or user-defined
  coordinates, with constraints (kept within their null space, or by projection with
  `-constraint_method projection`), bias potentials, and fixed or variable periodic cells.
- **Reaction paths**: chains of images (`nebmain`: NEB variants, string methods, DMF),
  growing and freezing strings (GSM, SE-GSM, FSM), iEIP (`ieipmain`), IDPP and geodesic
  interpolation, and the IRC (`ircmain`).
- **Transition-state workflows** (`run_autots`): from one structure or between two, with the
  search method named in the settings, then the path, the optimization of the transition
  state, and the IRC; the result is an HTML report.
- **Reaction-network mapping** (`run_mapper`): networks of minima and transition states from
  one or more structures, with dissociation channels, several electronic states, ONIOM and
  periodic systems, restarts, and an interactive HTML report.
- **Kinetics** (`run_kinetics`, `run_rcmc`): rate constants from transition-state theory and
  beyond it, master equations and the contraction of fast states, populations in time, and
  sensitivities.
- **Crossing points** of electronic states (MECP and MECI, `run_automecp`).
- **Vibrations and thermochemistry** (`freqmain`), molecular dynamics (`mdmain`), conformer
  and orientation searches (`confsearch`, `orientsearch`), relaxed scans (`relaxedscan`),
  rate constants of electron transfer (`etmain`, `docs/source/electron_transfer.md`), the
  distortion and interaction of the fragments of a structure or a path (`edamain`, `-eda`,
  `docs/source/energy_decomposition.md`), and
  the constants of bias potentials fitted as parameters of a model (`run_biasopt`), and bond
  dissociation energies (`run_bde`).
- **Built-in engines**: g-xTB 2.0.1 (preliminary; restricted, unrestricted, restricted
  open-shell and non-collinear, with analytic gradients, Hessians and third derivatives,
  checked against the official program), GFN0-xTB, GFN1-xTB (analytic Hessians, excited
  states by the TDA), GFN2-xTB, and GFN-FF, ports checked against xtb and tblite, with D3(BJ) and D4,
  and model potentials (LJ, EMT, EAM, MEAM, Tersoff); N-layer ONIOM with microiterations.
  Other engines through PySCF, tblite and ASE.
- **Tools**: a viewer and editor of structures for the browser (`moledit`,
  `docs/source/moledit.md`) and an MCP server (`docs/source/mcp.md`).

## Design

- Pure safe Rust core (`#![forbid(unsafe_code)]`); external crates limited to `faer`, `rayon`,
  `libm`, `ctrlc`, and `pyo3`.
- Exact derivatives through forward-mode automatic differentiation (`Dual` / `HyperDual`)
  applied per term.
- Pluggable step generators, Hessian updaters, step enhancers, and coordinate systems.
- Optimizers are ask/tell state machines, so they can be driven either by Rust calculators or by
  Python calculators (PySCF, tblite, ASE, ...).
- Periodic boundary conditions through minimum-image displacements throughout.

## Quick start

### Install

```bash
pip install mopt-py
```

installs the Python package with the compiled Rust core ("Building" below is for an install
from the source). The distribution is called `mopt-py` and is imported as `mopt_rs`
(`import mopt_rs`); it comes with the commands `optmain`, `nebmain`, `ieipmain`, `mdmain`,
`confsearch`, `relaxedscan`, `orientsearch`, `freqmain`, `ircmain`, `etmain`, `run_autots`,
`run_automecp`, `run_mapper`, `run_kinetics`, `run_rcmc`, `run_biasopt`, `run_bde`, `run_descriptors`, and
`moledit` (every `run_` command with a hyphen as well: `run-mapper`, `run-autots`, `run-automecp`, `run-rcmc`, `run-kinetics`, `run-biasopt`, `run-bde`, `run-descriptors`), `mopt-py
COMMAND ...` for any of them, and `mopt-mcp` (the MCP server). The
engines built into mopt-rs need nothing else: `-os gxtb` (g-xTB 2.0.1, preliminary, for
molecules of H to Lr), `-os gfn2xtb`, `-os gfn1xtb`, `-os gfn0xtb`, and `-os gfnff`
(GFN2-xTB, GFN1-xTB, GFN0-xTB, and GFN-FF for H to Rn), and the model potentials
(`lj`, `emt`, `eam`, `meam`, `tersoff`). The engines of other packages are optional: none
is installed with mopt-rs, and each is imported only when a calculation uses it. Install the
ones you need: `pip install "mopt-py[pyscf]"` (`-pyscf`), `"mopt-py[tblite]"` (`-xtb`),
`"mopt-py[ase]"` (`-os ase:module:Class`), or `"mopt-py[qm]"` for PySCF, tblite and ASE
together. An engine whose package is missing says so when the run starts, with the command
that installs it, and

```bash
python -m mopt_rs.calculators
```

lists every engine with its package: the version installed, or the command to install it.

Without Python, `cargo build --release -p mopt-rs` makes `target/release/mopt`, which runs
the same commands with the built-in engines: `mopt optmain ...`.

### Examples

The inputs are in `examples/quickstart/`:

```bash
cd examples/quickstart
```

Every command below was run as it is written here. The command lines are those of the
examples in MultiOptPy's README, in the form mopt-rs takes them (`-spin` is the spin
multiplicity for every engine, for one; the differences are listed in
`docs/source/migration.md`). `-xtb GFN2-xTB` and `-pyscf` need tblite and PySCF; with
`-os gfn1xtb` in their place the same commands run on the engine built into mopt-rs
(`-os gfn2xtb` is the built-in GFN2-xTB, the method of `-xtb GFN2-xTB`).

Transition state from a guess (add `-freq` for the vibrational analysis):

```bash
optmain aldol_rxn_PT.xyz -xtb GFN2-xTB -opt rsirfo_block_bofill -order 1 -fc 5
```

Path between the structures of a directory (`-qsmv2` and `-qsm` work as well):

```bash
nebmain aldol_rxn -xtb GFN2-xTB -ns 50 -adpred 1 -nd 0.5
```

Transition state between two structures (iEIP):

```bash
ieipmain ieip_test -xtb GFN2-xTB
```

Molecular dynamics (Nose-Hoover chain, 100000 steps of 0.5 fs):

```bash
mdmain aldol_rxn_PT.xyz -xtb GFN2-xTB -temp 298 -traj 1 -time 100000
```

Conformers, a relaxed scan, and orientations of two molecules:

```bash
confsearch s8_for_confomation_search_test.xyz -xtb GFN2-xTB -ns 2000
relaxedscan SN2.xyz -nsample 8 -scan bond 1,2 1.3,2.6 -xtb GFN2-xTB -opt crsirfo_block_fsb -modelhess
orientsearch aldol_rxn.xyz -part 1-4 -ma 95 1 5 50 3 11 -nsample 5 -xtb GFN2-xTB -opt rsirfo_block_fsb -modelhess
```

Minimum under a bias potential (here an artificial force between two fragments, `-ma`), the
SN2 reaction of fluoromethane with hydroxide and an aldol reaction:

```bash
optmain SN2.xyz -ma 150 1 6 -pyscf -elec -1 -spin 1 -opt rsirfo_block_fsb -modelhess
optmain SN2.xyz -ma 150 1 6 -os gfn1xtb -opt rsirfo_block_fsb -modelhess
optmain aldol_rxn.xyz -ma 95 1 5 50 3 11 -xtb GFN2-xTB -opt rsirfo_block_fsb -modelhess
```

The workflow from a structure to transition states and their paths (a search by the method
named in the settings file, the path, the optimization of the transition state, the IRC),
with GFN2-xTB and with the same settings on the built-in engine; the result is
`autots_report.html` in the work directory:

```bash
run_autots aldol_rxn.xyz -cfg config_autots_run_xtb_test.json
run_autots aldol_rxn.xyz -cfg config_autots_builtin.json
```

`run_mapper` maps a reaction network from one or more structures: from each minimum a search
by the method named in its settings (single-ended searches such as `afir_ts`, `se_gsm` or
`gnt`, or double-ended methods between minima), then transition states and IRCs; the network
is in `reaction_network.json` of its run directory, with `mapper_report.html`. It also takes a
network to another surface (`-remap`, `-single_points`), searches the crossing points of
several electronic states (`states`), and solves the kinetics of the network (`kinetics=on`,
or `run_kinetics` afterwards), on ONIOM surfaces (a core relaxed in its environment) and in
periodic cells, fixed or variable, with pushes between molecules and on the cell for molecular
crystals (`docs/source/mapper.md`). What each command writes, the settings behind the options,
and what was observed in these runs are in `docs/source/quickstart.md`; every option is listed
in `docs/source/cli_reference.md`.

## Agents (MCP)

`python -P -m mopt_rs.mcp --root DIR` (or `mopt mcp --root DIR` for the Rust binary) is a
Model Context Protocol server over stdio: every implemented command is a tool that starts a
job (or a task) under `DIR/mcp_jobs/`, with tools to follow, wait for, stop, cancel, continue
and read the jobs, tools for components that answer at once (calculators, single points, model
Hessians, normal modes, coordinates, first images, superposition, bond graphs, dispersion,
Hessian updates), and the documentation, run directories and jobs as resources that can be
subscribed to. Nothing outside `DIR` is read or written for a request, and
settings that start other programs or load code are refused unless the server runs with
`--allow-external`. See `docs/source/mcp.md`.

## Building

The Rust workspace builds with Cargo:

```bash
cargo build --release --workspace
```

The Python package is built from the source with maturin (the distribution `mopt-py`,
imported as `mopt_rs`; a Rust toolchain is needed):

```bash
pip install .
```

The wheels of a release are for Linux (`manylinux_2_28_x86_64`) and Windows (`win_amd64`),
CPython 3.12 and later (abi3). On macOS, build one from the source; for example, with Rust
(rustup) and Python 3.12 or later:

```bash
python3 -m venv ~/mopt-wheel-venv && . ~/mopt-wheel-venv/bin/activate
pip install "maturin>=1.7,<2"
maturin build --release -o dist                  # a wheel for the architecture of this Mac
pip install dist/mopt_py-*.whl
```

`rustup target add x86_64-apple-darwin aarch64-apple-darwin` and `maturin build --release
--target universal2-apple-darwin -o dist` make one wheel for both architectures. The Rust code
depends on faer, rayon, libm, ctrlc and pyo3 only. These steps are an example: macOS was not
among the platforms the release was built and tested on.

## Documentation

The documentation is at <https://mopt-rs.readthedocs.io/en/stable/> (`stable` is the last
release).

Its sources are the Markdown files of `docs/source`. They are installed with the Python
package (`python -m mopt_rs.docs` lists them, `python -m mopt_rs.docs running` prints one)
and build as a web site with Sphinx:

```bash
python -m pip install -r docs/requirements.txt
```

```bash
python -m sphinx -b html docs/source docs/build/html
```

Read the Docs builds the site from `.readthedocs.yaml`. `.github/workflows/docs.yml` can publish
the same pages to GitHub Pages on every push to the default branch (in the repository settings,
Pages > Source must be "GitHub Actions").

## Code map

A map of the code (layers, how a run flows, where to change what) is in
`docs/source/architecture.md`.

## Citation

mopt-rs is archived on Zenodo, and `CITATION.cff` has the metadata (GitHub shows it as "Cite this
repository"). [10.5281/zenodo.25033971](https://doi.org/10.5281/zenodo.25033971) stands for all
versions and leads to the newest one; to say which version a result was made with, cite its own
DOI, which Zenodo gives with the release (2.5.0: [10.5281/zenodo.25033972](https://doi.org/10.5281/zenodo.25033972)):

```bibtex
@software{ss0832_mopt_rs,
  author    = {ss0832},
  title     = {mopt-py: Geometry optimization, saddle points, reaction paths, IRC, reaction-network mapping and kinetics for molecules and periodic systems, in Rust with a Python interface},
  year      = 2026,
  publisher = {Zenodo},
  version   = {2.6.0},
  doi       = {10.5281/zenodo.25033971},
  url       = {https://doi.org/10.5281/zenodo.25033971}
}
```

The log of a run names the papers of the calculator it used.

## Origins and compatibility

mopt-rs began as a reimplementation of MultiOptPy (v1.21.2) by the same author. It accepts
MultiOptPy's command lines (`optmain`, `nebmain`, `ieipmain`, ...) and settings files; where it
differs on purpose (bug fixes and corrected algorithms) is listed in
`docs/source/migration.md`.

MultiOptPy is archived on Zenodo:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18811289.svg)](https://doi.org/10.5281/zenodo.18811289)
([10.5281/zenodo.18811289](https://doi.org/10.5281/zenodo.18811289)). Results obtained with
MultiOptPy, or with mopt-rs where they build on MultiOptPy's methods, can cite it as

```bibtex
@software{ss0832_multioptpy_2025,
  author    = {ss0832},
  title     = {MultiOptPy: Multifunctional geometry optimization tools for quantum chemical calculations},
  year      = 2026,
  publisher = {Zenodo},
  version   = {v1.21.1},
  doi       = {10.5281/zenodo.18811289},
  url       = {https://doi.org/10.5281/zenodo.18811289}
}
```

```
ss0832. (2026). MultiOptPy: Multifunctional geometry optimization tools for quantum chemical
calculations (v1.21.1). Zenodo. https://doi.org/10.5281/zenodo.18811289
```

## Generative AI used in development

mopt-rs was developed using generative AI, primarily Claude Opus 5.5 and Claude Fable 5.2 (both from Anthropic) and GPT-6.2 Astra (from OpenAI).

## License

GPL-3.0-or-later. Copyright (C) 2023-2026 ss0832.
