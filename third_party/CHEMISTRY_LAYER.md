# The chemistry layer (`crates/mopt-chem`)

`crates/mopt-chem` (SMILES, perception, 3D structures, UFF, structure edits, descriptors) and
its WebAssembly build `crates/mopt-wasm` are written in Rust for mopt-rs. Parts of them are
ported from, or follow, the programs below; this file records what came from where and the
licences that apply.

## mmff-rs 0.2.9 (GPL-3.0-or-later, by the author of mopt-rs)

https://github.com/ss0832/mmff-rs, tag v0.2.9 (commit cfcd3bc92a06f3f118b85881f2eabd80d9bfb9fe),
read on 2026-12-07. Copyright (C) 2026 ss0832, GPL-3.0-or-later, as mopt-rs. mmff-rs is not a
dependency; the following were ported:

- `src/uff.rs` -> `crates/mopt-chem/src/uff.rs`: the UFF atom typing from elements and bond
  orders, the bond, angle (three-term and periodic forms through Chebyshev polynomials),
  torsion (sp3-sp3, sp2-sp2, sp2-sp3, group-16 and propene rules, divided by the torsions of the
  bond), inversion and van der Waals terms, and the smooth switch of the van der Waals term
  between 10.8 and 12 Angstrom (`src/periodic.rs`, `switched`). The forms of the terms of
  `src/kernel.rs` (`AnglePotential::Uff`, `TorsionPotential::Fourier`, `ImproperPotential::Uff`,
  `RadialPotential::LennardJones`) are written out with their analytic gradients. Differences:
  energies in kcal/mol and lengths in Angstrom; the angle term of `O_R` and `S_R` (natural
  angles 110 and 92.1 degrees with the sp2 suffix), which mmff-rs refuses, takes the periodic
  form of order 3; an ambiguous metal type takes the type of the right coordination number
  instead of an error.
- `data/uff_1992.tsv` -> `crates/mopt-chem/src/data/uff_1992.tsv` (unchanged values, LF line
  ends), the transcription of the UFF parameters of RDKit; see below.
- `src/editing.rs` -> `crates/mopt-chem/src/edit.rs` and `crates/mopt-chem/src/fragments.rs`:
  the multi-port graph rewrite (growth of a selected atom into the smallest complete
  substituent, never into a ring; the bonds out of the selection; the search over port
  assignments with its cost of distances, directions and projections; placement of one-port
  fragments on the bond axis with turns about it taken from the Sobol sequence, and of several
  ports by the rotation of Horn; the soft repulsion of the new atoms; excision with the rigid
  shift of one side; insertion of a linker at 0.33 and 0.67 of the bond; ligand substitution),
  the covalent and van der Waals radii it uses, and the fragment catalog: the 182 names of
  `FragmentTemplate::BUILTIN_NAMES`, their short names and SMILES (`builtin_smiles`; the
  hand-made templates of hydrogen, the halogens, methyl, ethyl, tert-butyl, phenyl, methylene,
  ethylene and carbonyl written as SMILES). Not ported: periodic cells, SMARTS selectors,
  stable atom identifiers, coordination-site records, the loose cleanup for structures without
  bond orders. Fragment geometries are built by the 3D builder of mopt-chem instead of the
  fragment relaxation of mmff-rs.

## chematic 0.4.29 (MIT; vendored by mmff-rs)

https://github.com/kent-tokyo/chematic, crates `chematic-smiles` and `chematic-core` 0.4.29 as
vendored in mmff-rs 0.2.9 (`vendor/chematic-*-0.4.29`), declared `MIT OR Apache-2.0`, used here
under the MIT option. What was followed:

- `chematic-smiles/src/parser.rs`: the structure of the recursive-descent SMILES parser and its
  bookkeeping of the neighbours of a stereo centre in the order of the string (the preceding
  atom, the implicit hydrogen, ring closures at their digits resolved when the ring closes,
  branches, the next atom) -> `crates/mopt-chem/src/smiles.rs`;
- `chematic-core/src/kekulization.rs`: Kekule forms as a perfect matching of the aromatic atoms
  that need a double bond, with Edmonds' blossom algorithm for odd rings ->
  `crates/mopt-chem/src/perceive.rs` (the rule for which atoms need a double bond is written
  from the valences here).

The licence of chematic is in [CHEMATIC_MIT_LICENSE.txt](CHEMATIC_MIT_LICENSE.txt) (the text of
`data/licenses/CHEMATIC-MIT.txt` of mmff-rs 0.2.9).

## RDKit (BSD-3-Clause): the UFF parameter table

The 127 UFF atom types of `crates/mopt-chem/src/data/uff_1992.tsv` (r1, theta0, x1, D1, zeta,
Z1, V1, U1, Xi, hardness, radius) are those of RDKit, `Code/ForceField/UFF/Params.cpp` at commit
56506230d241dff5ec85740fda06fb5232c0b068 (https://github.com/rdkit/rdkit), as transcribed by
mmff-rs. The parameters are those of A. K. Rappe, C. J. Casewit, K. S. Colwell,
W. A. Goddard III, W. M. Skiff, J. Am. Chem. Soc. 1992, 114, 10024-10035. RDKit is used in
the tests of mopt-chem only as a source of reference structures (made once in a separate Python
environment; no RDKit code is included).

The licence of RDKit is in [RDKIT_BSD3_LICENSE.txt](RDKIT_BSD3_LICENSE.txt) (the text of
`data/licenses/RDKIT-BSD-3-Clause.txt` of mmff-rs 0.2.9).

## Written from publications

- Crippen logP (`crates/mopt-chem/src/descriptors.rs`): the 72 atom types and their
  contributions of S. A. Wildman, G. M. Crippen, J. Chem. Inf. Comput. Sci. 1999, 39, 868-873,
  Table 1; the definitions of the types are written as tests on the graph, not as SMARTS. The
  values were checked against the table of the paper as reproduced in the documentation of
  MolModa (Durrant lab, University of Pittsburgh, CC BY-SA 4.0), which cites the paper. The
  table defines no members of the metal types Me1 and Me2; the grouping of the `Crippen.txt`
  data file of RDKit (main-group metals and metalloids; transition metals) is used, and the
  values of the tests are compared with RDKit's `Crippen.MolLogP` (no RDKit code or data file
  is included).
- SSSR: J. D. Horton, SIAM J. Comput. 1987, 16, 358-366 (candidate cycles) with Gaussian
  elimination over GF(2); bridges: R. E. Tarjan, SIAM J. Comput. 1972, 1, 146-160.
- Aromaticity: the Hueckel 4n+2 rule on the Kekule form, ring by ring, pairs of fused rings,
  fused systems.
- SMILES: the OpenSMILES specification (opensmiles.org); D. Weininger, J. Chem. Inf. Comput.
  Sci. 1988, 28, 31-36.
- Bond orders from coordinates: the rules of the SMILES writer of mopt-rs
  (`crates/mopt-rs/src/workflow/explore/smiles.rs`), with Pyykko and Atsumi covalent radii.
- Rotation fits: B. K. P. Horn, J. Opt. Soc. Am. A 1987, 4, 629-642; L-BFGS: D. C. Liu,
  J. Nocedal, Math. Program. 1989, 45, 503-528; the random numbers: SplitMix64 (G. L. Steele,
  D. Lea, C. H. Flood, OOPSLA 2014).

## Reference data of the tests

`crates/mopt-rs/tests/data/chem/` holds the outputs of RDKit 2026.09.3 (structures from
SMILES by ETKDG v3 and MMFF94; Crippen logP values) and of mmff-rs-python 0.2.9 (UFF
energies and edited structures), made once in a separate Python environment; the tests do not
need either program.
