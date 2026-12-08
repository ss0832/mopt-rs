# API reference (Python and Rust)

mopt-rs has two programming interfaces besides its commands: the Python package `mopt_rs`
and the Rust library `mopt_rs` (crate `mopt-rs`). Both references are generated from the
sources, so they are complete and never out of date; this page says where they are and how
to make them where the web site is not at hand.

## Python: `mopt_rs`

On the web site the reference is under **API Reference** in the table of contents (the pages
below `autoapi/mopt_rs/`). It is made by `sphinx-autoapi` from the sources of
`python/mopt_rs`: every module, class, and function with its signature and docstring,
the compiled module `mopt_rs._core` among them (from its stub `_core.pyi`). Nothing is
imported for it, so the pages build without the Rust toolchain.

```{eval-rst}
* `Python API reference <autoapi/mopt_rs/index.html>`_
```

Without the site, the same text is in the installed package:

```text
python -c "import mopt_rs; help(mopt_rs)"            # the names of the package
python -c "import mopt_rs; help(mopt_rs.run)"        # one function
python -m pydoc mopt_rs.kinetics                     # one module
```

The parts of the package:

| Module | What it holds |
|---|---|
| `mopt_rs` | the names most scripts need: `run`, `Task`, `Optimizer`, `StepMethod`, `NativeCalculator`, `relax_band`, the searches between two structures, xyz input and output |
| `mopt_rs.calculators` | the calculators written in Python (PySCF, tblite, dxtb, ASE, programs driven through files) and the base class of your own |
| `mopt_rs.optimize`, `mopt_rs.irc`, `mopt_rs.md`, `mopt_rs.confsearch`, `mopt_rs.orient`, `mopt_rs.saddles`, `mopt_rs.ieip`, `mopt_rs.bitss`, `mopt_rs.dmf` | the computations, one module per kind |
| `mopt_rs.kinetics` | kinetic networks, rate constants, and their derivatives |
| `mopt_rs.workflows`, `mopt_rs.mapper_plugins` | the workflows (AutoTS by hand, the reaction network of the mapper) and exploration methods written in Python |
| `mopt_rs.chem` | the chemistry layer (crates `mopt-chem` and `mopt-descriptors`, the operations of the `moledit` page): structures from SMILES, perception of a molecule from coordinates, UFF, the structure edits, the descriptors of the graph and the geometry, one descriptor by its name, the files of other programs (Gaussian, ORCA, VASP, xtb, cube, Molden, fchk, wfn, wfx), IR and Raman spectra; through `mopt_rs._core.chem_call` (a JSON request) |
| `mopt_rs.bde`, `mopt_rs.descriptors` | `run_bde` and `run_descriptors` run on a structure, their tables read back as objects (`bond_dissociation_energies`, `descriptors`) |
| `mopt_rs.cli` | the commands (`optmain`, `nebmain`, ...) as functions |
| `mopt_rs.mcp` | the MCP server |
| `mopt_rs.docs` | these documents, as installed with the package |
| `mopt_rs._core` | the compiled module (Rust); the modules above are built on it |

`python_workflows.md` shows the package in use.

### Structures from SMILES, edits, bond energies and descriptors

`mopt_rs.chem` builds and edits structures with the chemistry layer of mopt-rs (the code the
page of `moledit` runs), and `mopt_rs.bde` and `mopt_rs.descriptors` run `run_bde` and
`run_descriptors` and return their tables as objects, so that a script can go from a SMILES to
numbers and feed them to the computations of `python_workflows.md`:

```python
from mopt_rs import chem
from mopt_rs.bde import bond_dissociation_energies
from mopt_rs.descriptors import descriptors

ethanol = chem.from_smiles("CCO")                     # 3D with UFF; .elements, .coords (Angstrom)
o = ethanol.elements.index("O")
h = min((i for i, e in enumerate(ethanol.elements) if e == "H"),
        key=lambda i: sum((a - b) ** 2 for a, b in zip(ethanol.coords[i], ethanol.coords[o])))
ether = chem.edit(ethanol, "replace", target=[h], fragment="methyl")
print(chem.to_smiles(ether), chem.graph_descriptors(ether)["logp"])
ether.write("methoxyethane.xyz")                      # the line "charge multiplicity" included

bde = bond_dissociation_energies("methoxyethane.xyz", "gxtb")
for line in bde.bonds:
    print(line.bond, line.cleavage, round(line.dh_kcal_mol, 1))

d = descriptors("methoxyethane.xyz", "gxtb", desc=["reactivity"])
print(d.global_values["homo"], [a["mulliken"] for a in d.atoms], d.value("koopmans_ip"))
```

`chem.read_file` reads the outputs of other programs (structures, modes with intensities,
shieldings, charges, orbitals, grids), `chem.read_wavefunction` Molden, fchk, wfn and wfx files,
and `chem.call(op, ...)` any operation of the layer by name (the table of `mopt_wasm::api`).
The run directories of `run_bde` and `run_descriptors` stay (`.directory`); the structures go
to the computations of `python_workflows.md` as `read_xyz` gives them.


## Rust: crate `mopt-rs`

On the web site the reference is rustdoc's, under `rust/`:

```{eval-rst}
* `Rust API reference <rust/mopt_rs/index.html>`_
```

In a checkout it is made with

```text
cargo doc --no-deps -p mopt-rs --open
```

which writes `target/doc/mopt_rs/index.html`. The workflows that publish the site run the
same command and copy `target/doc` to `docs/build/rustdoc/rust`, from where Sphinx takes it
(`docs/source/conf.py`).

The modules of the library:

| Module | What it holds |
|---|---|
| `mopt_rs::domain`, `mopt_rs::io` | structures, charges and multiplicities, units; xyz and the other files |
| `mopt_rs::pes` | the `Calculator` trait, the registry of calculators, the built-in methods (`pes::native`), bias potentials, ONIOM |
| `mopt_rs::opt` | the optimizers: step generators, Hessian updates, trust radii, the state machines |
| `mopt_rs::coord` | coordinate systems |
| `mopt_rs::path`, `mopt_rs::irc` | chains of images (NEB and others), the searches between two structures, reaction paths |
| `mopt_rs::md`, `mopt_rs::vib`, `mopt_rs::kinetics`, `mopt_rs::analysis` | molecular dynamics, vibrations and thermochemistry, kinetics, analyses |
| `mopt_rs::workflow` | the drivers that run a computation with its files, restarts, and observers; the mapper |
| `mopt_rs::cli` | the commands and their option tables |
| `mopt_rs::math`, `mopt_rs::core_infra` | linear algebra, automatic differentiation, logging, parallelism |

`architecture.md` explains how these fit together.
