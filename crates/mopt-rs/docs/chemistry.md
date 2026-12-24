# The chemistry layer (`mopt-chem`)

mopt-rs has a chemistry layer of its own, the crate `mopt-chem` (in Rust, with no dependency but
`libm`, so that it also runs in a browser as WebAssembly). It reads SMILES, perceives rings,
aromaticity and bond orders, builds 3D structures, relaxes them with the Universal Force Field
(UFF), edits structures with a catalog of fragments, and computes a few descriptors. It is
reached from Rust as `mopt_rs::chem` (the crate itself), and `mopt_rs::io::smiles_input::
system_from_smiles(text, seed)` turns a SMILES string into a relaxed `MolecularSystem`.

```rust
use mopt_rs::chem::{build, smiles, uff, edit, fragments::Fragment, descriptors};

let mol = smiles::parse("C[C@H](N)C(=O)O")?;             // L-alanine
let (full, xyz) = build::embed(&mol, 0)?;                 // hydrogens as atoms, Angstrom
let e = uff::energy(&full, &xyz)?;                        // kcal/mol
let s = edit::Structure::new(full, xyz)?;
let h = s.molecule.tetrahedral[0].neighbors[1];           // the H on the stereo centre
let r = edit::replace(&s, &[h], &Fragment::builtin("methyl")?, &edit::EditOptions::default())?;
let logp = descriptors::crippen_logp(&mol);
```

## SMILES

The parser reads OpenSMILES: the organic subset (`B C N O P S F Cl Br I`, aromatic `b c n o p
s`, `*`), atoms in brackets (isotope, element, aromatic `se as te`, `@`, `@@`, `@TH1`, `@TH2`,
hydrogen count, charge `+ ++ +2 - -- -2`, atom class `:n`), bonds `- = # $ : / \` and the dative
bond `->`, ring closures `1`..`9`, `%nn`, `%(nnn)`, branches, and `.` between molecules.
Aromatic input gets a Kekule form (an `n` of pyrrole written without its hydrogen is read as
`[nH]`); aromaticity is then perceived again by the Hueckel rule, so `c1ccccc1` and
`C1=CC=CC=C1` give the same graph. Tetrahedral centres keep their neighbours in the order of
the string; a three-coordinate centre with `@` (a sulfoxide) takes its lone pair as the
implicit neighbour. `/` and `\` become the cis/trans configuration of the double bond they
flank. `@SP`, `@TB`, `@OH` and `@AL` are read and dropped (no configuration); reaction SMILES and
SMARTS are not read. `smiles::write` writes a SMILES of a graph (not
canonical; the canonical writer of mopt-rs works from coordinates,
`workflow::explore::smiles`).

## Perception

- **Rings**: the smallest set of smallest rings (Horton's candidates, Gaussian elimination over
  GF(2)), and which bonds are in rings.
- **Aromaticity**: 4n+2 electrons per ring of the SSSR, per pair of fused rings and per fused
  system (azulene); lone pairs of N, O, S, P count 2, exocyclic C=O makes 0 (2-pyridone is
  aromatic, benzoquinone is not).
- **Bond orders from coordinates** (`perceive::from_geometry(elements, coords, charge)`): bonds
  within 1.2 times the sums of the covalent radii, bonds to metals dative, bond orders by the
  usual valences (raised a maximum matching at a time, shorter bonds first), nitro groups as
  `[N+](=O)[O-]`, sulfones and phosphates with double bonds, charges of the usual ions and the
  rest of the total charge on atoms that still lack a bond: the rules of the SMILES writer of
  mopt-rs.

## 3D structures

`build::embed(&mol, seed)` makes the hydrogens atoms, lays out every ring system (rings as
regular polygons, fused on their shared bonds, spiro rings across, bridges out of the plane),
fits it to the angles of the ring sizes with a short minimization of distance restraints (with
the configuration of ring atoms that have three ring neighbours as a signed volume), and then
places all other atoms along a spanning tree: each atom puts its neighbours in the directions of
its ideal polyhedron (anti torsions first, gauche and eclipsed when they crowd less), with the
parity of every tetrahedral centre and the side of every configured double bond as the SMILES
says. UFF relaxes the result; when a configuration was lost or two atoms overlap, it starts
again from the next seed (eight starts at most). The same seed gives the same structure, also in
WebAssembly.

Checked: of the 362 SMILES of `crates/mopt-rs/tests/data/chem/roundtrip_input.smi` (functional
groups, aromatic and heteroaromatic rings, fused, bridged and spiro rings, R/S and E/Z, ions,
zwitterions, drugs, sugars, steroids, nucleosides) all are built, and for the 349 whose
configurations are all given the canonical SMILES that mopt-rs writes from the built structure is
the one it writes from the RDKit structure (ETKDG and MMFF94) of the same SMILES
(`tests/chem_layer.rs`); the other 13 leave a configuration open or are salts. A double bond
without a configuration comes out E where its heavy substituents allow.

## UFF

UFF (Rappe et al. 1992) as in mmff-rs 0.2.9, with the parameters of RDKit: typing from elements
and bond orders, bonds, angles, torsions, inversions and van der Waals terms (switched off between
10.8 and 12 Angstrom), no electrostatics. `uff::energy`, `uff::Uff::energy_gradient` (analytic),
and `uff::relax` (L-BFGS, with frozen atoms). On 38 molecules the energies equal those of
mmff-rs to 1e-6 (relative). Differences from mmff-rs: `O_R` and `S_R` (furan, thiophene) get
the periodic angle term of order 3 where mmff-rs refuses them; an ambiguous metal type takes the
type of its coordination number instead of an error.

## Structure edits

On a structure (molecule with hydrogens as atoms, coordinates), as the editor of mmff-rs 0.2.9:

| Function | What it does |
|---|---|
| `edit::replace(s, target, fragment, options)` | replace the group of the selected atoms (grown into the smallest substituent whose bonds out of it match the ports of the fragment; never into a ring) by a fragment of 1 to 4 ports |
| `edit::delete(s, target, caps, options)` | delete atoms (with their hydrogens) and cap the cut bonds with hydrogens |
| `edit::insert(s, left, right, fragment, options)` | insert a two-port linker into a bond (a methylene into a chain) |
| `edit::contract(s, target, fragment, options)` | replace a linker by a shorter one, or with no fragment remove it and join the cut ends |
| `edit::resize(s, target, fragment, options)` | replace a linker by another two-port linker |
| `edit::excise(s, target, order, options)` | remove a bridge with two bonds out of it and bond the atoms it bridged |
| `edit::ligand(s, center, remove, add, geometry, vacant, options)` | remove whole ligands of a metal (a multidentate ligand with all its donors) and bind new ones at the free sites of a coordination polyhedron (linear, trigonal planar, tetrahedral, square planar, trigonal bipyramidal, octahedral, or given directions) |

Fragments are the 182 of mmff-rs (`fragments::NAMES`: substituents such as `methyl`, `phenyl`,
`2-pyridyl`, `nitro`, `tert-butoxycarbonyl`; linkers such as `methylene`, `amide`,
`phenylene`, `piperazine-1,4-diyl`; the three-port Ph-SMAP cage; tetrahedral hubs) or any SMILES
with ports `[*:1]`, `[*:2]`, ... (`[*:1]->N` is an ammine ligand bound by a dative bond). After
an edit the new atoms are pushed off the others and UFF tidies the structure (300 steps at most;
`options.frozen` atoms stay); an edit that loses a configuration of the graph or turns a retained
double bond over, or that leaves hard-sphere contacts of the new atoms, is refused. On 14 edits
(replacements, insertions, excision, contraction, resizing, deletions) the edited molecules equal
those of mmff-rs (compared as canonical SMILES).

## Descriptors

`descriptors::crippen_logp` (Wildman and Crippen 1999, 72 atom types) and `descriptors::
descriptors` (formula, weight, heavy atoms, charge, rings, aromatic rings, rotatable bonds,
hydrogen-bond donors and acceptors as Lipinski, fraction of sp3 carbons, logP).

## Fragments

`groups::fragments(elements, coords, charge, mode)` puts the atoms into fragments for the
interaction regions of IGM and IGMH ([moledit](moledit.md)): `molecules` (atoms closer than 1.2
times the sum of their covalent radii joined), `groups` (the rigid groups: the perceived graph cut
at every single bond between two heavy atoms that is in no ring; every hydrogen with its atom),
`atoms` (every heavy atom with its hydrogens), `auto` (the molecules, or the rigid groups of one
molecule), with the covalent bonds cut between fragments.

## In the browser

`crates/mopt-wasm` is the same layer as a WebAssembly module (`tools/wasm/build.sh`, stored in
`crates/mopt-rs/assets/mopt_chem.wasm.b64`), with the wavefunctions, grids, isosurfaces, IGM
and shape descriptors of `mopt-descriptors`; the page of [moledit](moledit.md) carries it. It
imports nothing and exports `memory`, `mopt_alloc`, `mopt_free` and `mopt_call`: a JSON request
such as `{"op": "embed", "smiles": "CCO", "seed": 0}` in, a JSON answer out (operations `parse`,
`write_smiles`, `embed`, `perceive`, `uff_energy`, `relax`, `edit`, `fragments`,
`descriptors`, and for the viewer `wavefunction` (Molden, fchk, wfn and wfx files),
`orbital_surface`, `isosurface`, `igm`, `geometry_descriptors`, `descriptor`, `walsh`,
`read_file` (the outputs of Gaussian, ORCA, xtb and VASP, cube, CHGCAR and LOCPOT files),
`modes_from_hessian`, `spectrum`, `nmr_spectrum`; grids and triangles as base64 of 32-bit floats;
see the documentation of `mopt_wasm::api`). The hash of the sources stored with
the module covers `crates/mopt-chem`, `crates/mopt-descriptors` and `crates/mopt-wasm`.

## Limits

- The 3D builder is meant for organic and main-group molecules; metal complexes get the
  polyhedra of their coordination numbers and UFF parameters, which UFF describes roughly.
  Cages with many fused rings (fullerenes) are not laid out well.
- One conformer per seed: no conformer search (use `confsearch`).
- No configuration of double bonds in rings below eight atoms (they are cis), of allenes, of
  square-planar or octahedral centres.
- UFF has no charges; it is a force field for shapes, not for energies of reactions.
- Crippen logP follows the paper's types as tests on the graph. The paper does not define its
  two metal types: Me1 is taken as the main-group metals and metalloids (B, Si, Ge, As, Se and
  heavier, groups 1 and 2) and Me2 as the transition metals, lanthanides and actinides; noble
  gases contribute 0. For 350 of 362 test molecules the value equals RDKit's `MolLogP`; the
  others differ where RDKit widens a type beyond the paper's table (sulfur doubly bonded to O or
  N, alkali cations) and for azulene (aromaticity of the fusion bond). Molar refractivity and
  TPSA are not provided.
