# Viewing and editing structures (`moledit`)

`moledit` writes one page for the browser with a structure in it, and runs the same structure
edits on the command line. In the page the structure is drawn, atoms are chosen by clicks and
placed by clicks, distances, angles, dihedrals, elements, hydrogens and substituents are changed by
hand; the edits, the 3D build from SMILES and the UFF clean-up of the chemistry layer
([`mopt-chem`](chemistry.md)) run in the page as WebAssembly; trajectories are played; Molden,
fchk, wfn and wfx files give orbitals, densities, normal modes, charges and the dipole; the outputs
of Gaussian, ORCA, xtb and VASP give their structures, modes, intensities, shieldings and charges,
and IR, Raman and NMR spectra are drawn from them; cube, CHGCAR and LOCPOT files give their grids
as isosurfaces; descriptors and the interaction regions of IGM and IGMH are shown. The result is
saved as XYZ. Nothing leaves the page: it needs no network and no other program.

```bash
moledit start.xyz                         # writes start_editor.html beside it
moledit ts.gjf -o edit.html               # gjf, com, mol, sdf, mol2, inp are converted to xyz first
moledit                                   # moledit.html, empty: paste, drop, build or draw a structure
moledit wfn.molden                        # orbitals, modes, every frame of the file
moledit mol.wfx                           # an AIM file: orbitals, density, IGMH
moledit freq.log                          # Gaussian output: structures, modes, IR/Raman, NMR
moledit orca.out                          # ORCA output (also orca.hess, xtb's g98.out)
moledit density.cube                      # a grid: isosurfaces without a basis
moledit CHGCAR                            # VASP: the cell and the density (also LOCPOT, POSCAR, OUTCAR)
moledit dimer.xyz --charges gxtb          # Mulliken charges and orbitals of the built-in g-xTB
moledit dimer.xyz --igm igm --fragments "1-3;4-6"     # IGM regions computed by the command
moledit salicylaldehyde.xyz --igm igm     # one molecule: its rigid groups (--fragments auto)
moledit wfn.fchk --igm igmh               # IGMH from the density of the wavefunction

moledit smiles "CC(=O)Oc1ccccc1C(=O)O" -o aspirin.xyz
moledit edit replace mol.xyz --target 12 --fragment phenyl
moledit edit ligand cplx.xyz --center 1 --remove 4 --add "[*:1]->N" "[*:1]->N" --geometry square-planar
moledit relax mol.xyz --frozen 1-3
moledit descriptors mol.xyz
```

`mopt-py moledit ...` and `mopt moledit ...` are the same command. An xyz file is put in the page as
it is: every frame of a trajectory can be chosen and played, and the cell of extended XYZ
(`Lattice=`) is drawn and kept in the file that is saved.

## The page

- **Structure**: paste XYZ or any file of the list below, choose files, or drop them on the
  section (a Molden file and its `<stem>_spinors.json` together); "Load the text" reads what is in
  the box. Lines of atoms without the count and the comment are read as well.
- **Figure**: drag to turn, Shift+drag (or the right button) to move, the wheel to zoom, "Fit" to see
  all. Labels (element and number, element, number, charge, none), the style (ball and stick,
  sticks, space-filling) and the colours (by element or by charge: red negative, white neutral,
  blue positive, full at one charge) are chosen above it. Bonds are drawn where two atoms are
  closer than 1.2 times the sum of their covalent radii (without the images of a cell). The dipole
  is an arrow from the centre of the atoms (0.5 Angstrom per debye).
- **Choosing**: with the tool "Choose atoms", a click chooses an atom or lets it go, as many as
  wanted. The first four are named A, B, C, D in the order of the clicks, the others 5, 6, ...
  "Choose none" and Esc let all go.
- **Placing**: with the tool "Draw" (or after a click on the palette), a click on empty space places
  the element or group of the palette: bonded to the chosen atom (the last one chosen), in the
  direction of the click at the depth of that atom, at the sum of the covalent radii; with no atom
  chosen, at the click at the depth of the centre of the view. The new atom is then chosen, so
  that clicks go on building a chain; a click on an atom chooses it as the next one to bond to.
  Groups (Me, Et, Ph, OH, NH2, CN, NO2, COOH, CF3, tBu and every group of the list) are turned
  about the new bond to where they are farthest from the other atoms. "fill new atoms with H"
  adds hydrogens up to the usual valence of a new atom.
- **One atom**: change its element; "Add one H" puts a hydrogen in the direction farthest from its
  bonds; "Fill with H" adds as many as its usual valence leaves (C 4, N 3, O 2, S 2, P 3, B 3, Si 4,
  halogens 1, ...), the bond orders guessed from the lengths against the sum of the covalent radii
  (below 0.83 of it triple, below 0.91 double, below 0.95 one and a half; a bond to a metal counts one).
  "Fill every atom with H" does it for every atom; metals are left as they are.
- **Two atoms**: the distance A-B, typed or with the slider (the figure follows the slider before it
  is applied), moving the fragment of B (every atom on the side of B of the bond), B alone, both
  fragments, or both atoms (half each). "Replace the side of B" puts a group in place of B and every
  atom on its side: one of the 127 groups listed (names of mmff-rs such as `tert-butyl`,
  `2-pyridyl`, `trifluoromethoxy`, or short names: `h`, `f`, `cl`, `me`, `et`, `ipr`, `tbu`, `ph`,
  `oh`, `ome`, `nh2`, `nme2`, `cn`, `no2`, `cho`, `cooh`, `cf3`, `sime3`, `boc`, ...).
- **Three atoms**: the angle A-B-C, moving the fragment of C, C alone, the fragment of A, A alone, or
  both fragments (half each).
- **Four atoms**: the dihedral A-B-C-D, turning the side of C (with D) about the bond B-C, D alone,
  the side of B (with A), or both sides.
- **Any number of atoms**: "Move the chosen atoms" moves them as one rigid piece. "Whole molecule"
  adds every atom joined by bonds to those chosen, "Side of B" (two atoms chosen) takes the atoms on
  the side of B of the bond A-B, "The others" the atoms that are not chosen. The arrows move the
  piece by the step along the axes of the view, and the buttons below turn it by the angle about
  those axes, through its centre or through atom A. With "Dragging moves them" a drag on the figure
  moves the piece and Shift+drag turns it; without the tick, Alt+drag and Alt+Shift+drag do so.
  Each move is one step of Undo.
- **Ellipsoids of `-aerp` and `-aerpv2`**: the asymmetric (ovoid) repulsive potentials are drawn
  as half-transparent surfaces with their six semi-axes, each turned about its bond to where the
  potential is lowest, as a calculation turns it. Give them on the command line
  (`moledit mol.xyz -aerp 1.0 1.8,1.8,1.8,1.8,2.0,2.0 2.5 1,2 0`) or write the same text under
  "Ellipsoids"; "Add for A, B" writes a line for two chosen atoms. The surface is that of the
  semi-axes, or where a chosen element is at the minimum of the potential. They follow the atoms when
  these are moved, and the energy of the potential and the deepest atom are shown.
- **Soft bodies of `-softbody`** (the substituents of [model ligands](model_ligands.md)) are drawn in the same
  place as ellipsoids on their bonds, with the ratios of their axes:
  `moledit pre.xyz -softbody 1.7 10 0 0 2.5 2.2 1.6 2,3 4,5 0 1.7 10 0 0 2.5 2.2 1.6 2,4 3,5 0`. The surface is the
  one from which their repulsion counts. A flat body is drawn at the angle about its bond at which its energy
  is lowest; a calculation takes the mean over all angles.
- In a ring a "fragment" cannot be cut off by one bond: the atom alone moves, and the page says so.
- Delete removes the chosen atoms; every change is undone (Undo, Ctrl+Z) and done again (Redo,
  Ctrl+Y), up to 200 steps. "Save XYZ" downloads `<name>_edited.xyz`, "Copy XYZ" puts it on the
  clipboard.
- The comment line of the file stays as it was until the structure is changed. Then every number
  in it is dropped (an energy, `energy=-1955.79`, `E -76.4`, and other values of the structure
  before), its words, `Lattice=` and `pbc=` are kept, and `(edited with moledit)` is added; undoing
  every change brings the comment back.

### Build and clean up, edits (mopt-chem)

These run the code of `mopt-chem` in the page (the WebAssembly module of
[the chemistry layer](chemistry.md), the same functions as the command line).

- **SMILES**: "Build 3D" makes a structure of a SMILES (the 3D build of mopt-chem relaxed with UFF;
  the seed chooses another start).
- **UFF clean-up**: relaxes the structure with UFF; atoms marked with "Hold chosen" (a green dashed
  ring) stay where they are, here and in the edits. "UFF energy" gives the energy and its terms.
- **Edits** on the chosen atoms: replace (the group of the chosen atoms, grown into the smallest
  substituent whose bonds out of it match the ports of the fragment, by a fragment of one to four
  ports), delete (with hydrogen caps or without), insert (a two-port linker, a methylene by default,
  into the bond of the two chosen atoms), contract (a linker by a shorter one, or removed with its
  ends joined), resize (a linker by another), excise (a bridge removed and its two ends joined by a
  single, double or triple bond), ligand (the metal chosen first, then a donor atom of each ligand
  to remove — a multidentate ligand goes with all its donors —; the ligands to add, such as
  `[*:1]->N` for ammine, bound at the free sites of the polyhedron). Fragments are the 182 names of
  mopt-chem (`methyl`, `phenyl`, `methylene`, `amide`, `phenylene`, `piperazine-1,4-diyl`, ...) or a
  SMILES with ports `[*:1]`, `[*:2]`. After an edit UFF tidies the structure ("UFF after"), the held
  atoms fixed; an edit that loses a configuration or leaves atoms in contact is refused with the
  reason.
- The bond graph of an edit is that of the last build or edit while the atoms stay those; otherwise
  it is perceived from the geometry (bond orders and formal charges from the positions, with the
  total charge of the field "Charge"), as on the command line.

### Playback

A trajectory (an xyz file of several frames), the frames of a Molden file (one `[Molden Format]`
block after the other) or its `[GEOMETRIES]` are played: ◀ and ▶ step, "Play" runs at the frames
per second of the slider, "back and forth" turns at the ends instead of starting again, and the
slider below picks a frame. The view stays as it is while the frames change.

### The files the page reads

The readers are those of `mopt_descriptors` (also used by the command): written from the
descriptions of the formats and the layouts the programs print, not taken from another program.
The kind is told by the name (extension, or the names of VASP) or else by the content.

| File | What it gives |
|---|---|
| Molden (`.molden`, `.molf`) | frames, basis, orbitals (spherical and Cartesian d, f, g), modes with `[INT]` (IR, and Raman as a second column), charges |
| fchk (`.fchk`, `.fch`) | structure, basis (pure d, f, g; Cartesian d, f), orbitals, `Nuclear charges`, `Total Energy`, Mulliken charges, dipole, modes |
| wfn, wfx (AIM) | structure, orbitals on primitives (s to h), nuclear charges, energy; wfx also spins, charge, multiplicity |
| Gaussian output (`.log`, `.out`), xtb `g98.out` | every orientation (Standard, else Input), SCF energies, charge and multiplicity, frequencies with IR intensities (km/mol), Raman activities (A^4/amu) and the displacements (two decimals), NMR isotropic shieldings, Mulliken, Loewdin, APT, ESP, Hirshfeld and CM5 charges, orbital energies |
| ORCA output | every `CARTESIAN COORDINATES (ANGSTROEM)`, final energies, charge and multiplicity, frequencies, normal modes, IR (`Int`, km/mol; older tables `T**2`) and Raman activities, NMR shieldings, Mulliken, Loewdin, Hirshfeld and CHELPG charges, orbital energies of both spins |
| ORCA `.hess` | atoms, Hessian, frequencies, modes, IR and Raman |
| xtb `hessian` | the Hessian alone: dropped on a structure of as many atoms, it gives the normal modes of that structure (translations and rotations projected out) |
| cube (`.cube`, `.cub`) | atoms, grid (any step vectors, Bohr or Angstrom), every orbital or value per point |
| VASP `POSCAR`, `CONTCAR` (`.vasp`) | structure and cell (the symbols line of VASP 5 is needed; a file without it is refused rather than guessed) |
| VASP `OUTCAR` | the structures of the ionic steps, the cell, the modes of a vibrational calculation (Cartesian displacements where VASP wrote them, else the eigenvectors of the dynamical matrix, as the page notes) |
| VASP `CHGCAR`, `CHG`, `AECCAR*`, `PARCHG*`, `LOCPOT` | atoms, cell, the density (divided by the volume: e/A^3) and the magnetization of a spin-polarized file, or the potential (eV), the grid closed over the cell |

An output with several structures (an optimization) gives them as frames; the one its modes or
shieldings belong to is shown. Its first charges colour the atoms; its orbital energies (HOMO,
LUMO) are listed, but an output has no coefficients, so no isosurfaces: those need a Molden,
fchk, wfn or wfx file. The command takes every one of these files too (`moledit FILE`, and
`--wavefunction` a Molden, fchk, wfn or wfx file).

### Grids (cube, CHGCAR, LOCPOT)

A grid file sets the structure (and the cell) and fills "Grids": the sets of values (an orbital
of a cube, the density and the magnetization of CHGCAR, ...) with their ranges; "Show" draws the
surface of the value `iso` (and of `-iso` with "± both signs"; blue positive, orange negative) by
marching tetrahedra on the steps of the file, so oblique cells work; no basis is needed.

### Spectra (IR, Raman, NMR)

The page draws what a file gives (Gaussian or ORCA output, ORCA `.hess`, xtb `g98.out`, a Molden
file with `[INT]`). The Molden file of `optmain -freq -ir` and `freqmain -ir` has the infrared
intensities of mopt-rs ([vibrations.md](vibrations.md)); Raman activities and NMR shieldings are not
computed.

- IR and Raman: a stick per mode at its wavenumber times the scale factor ("scale", e.g. 0.96 for
  a harmonic B3LYP calculation; imaginary modes left out), broadened by Lorentzian or Gaussian lines
  of unit area and the full width at half maximum "width" (cm^-1); IR is drawn with the wavenumber
  falling to the right. A click on a peak animates its mode.
- NMR: the chemical shift of an atom is `delta = sigma_ref - sigma` (ppm) with the isotropic
  shielding `sigma` of the file and the shielding of the reference `sigma_ref`, typed or taken
  from a file of the reference compound ("reference file": the mean shielding of its atoms of the
  nucleus, e.g. the hydrogens of tetramethylsilane computed the same way). Atoms that are
  equivalent by the bond graph mopt-chem perceives (colour refinement of the elements and bond
  orders: topologically equivalent atoms, so diastereotopic atoms are grouped) make one peak at
  their mean shift, of height their number. A click on a peak lights its atoms (yellow rings).
  Couplings are not drawn.
- "CSV" saves the sticks (comment lines `# stick,mode_or_atoms,position,intensity`) and the curve
  (`x,y`); "SVG" a drawing with axes.

### Orbitals, modes, charges

A Molden, fchk, wfn or wfx file gives, for every frame:

- the orbitals (energies in eV, occupations, HOMO and LUMO marked; alpha and beta for an open
  shell): "Orbital" draws the surfaces of the value `±iso` (blue positive, orange negative) on a
  grid of the spacing given (Bohr) around the atoms, "Density" the surface of the density. The
  basis is read atom by atom: two atoms of one element may have different contractions (the q-vSZP
  basis of g-xTB depends on the charge of every atom), and every frame of a multi-frame file has its
  own basis and coefficients. Spherical d, f and g functions (`[5D7F]`, `[9G]`; fchk types -2, -3,
  -4) and Cartesian ones (Molden without those keys; fchk types 2 and 3; Cartesian g of fchk is
  refused, its order not being described) are read with s, p and sp shells; a Cartesian function
  is taken as normalized on its own (checked against PySCF's Molden files). A wfn or wfx file has
  its orbitals on primitive Cartesian functions (s to h): every primitive becomes a function, and
  the coefficients of the unnormalized primitives are multiplied by their norms.
- the spinors of a generalized (two-component) reference from `<stem>_spinors.json` (written beside
  the Molden file by mopt-rs): |psi|^2, |psi_alpha|^2, |psi_beta|^2, or the real and imaginary parts
  of the alpha and beta components.
- the normal modes (`[FREQ]`, `[FR-NORM-COORD]`; `Vib-Modes` of fchk), animated with the amplitude
  given for the atom that moves most.
- charges: those of the file (fchk `Mulliken Charges`), else the Mulliken charges of the orbitals;
  the dipole: that of the file (fchk), else the dipole of the nuclei and the density about the centre
  of the core charges. The core charges are the nuclear charges of the file where it gives them
  (fchk, wfn, wfx, and a Molden file that writes the charge of an effective core potential in its
  column of atomic numbers, as PySCF does); otherwise a valence basis (g-xTB) is recognised by its
  number of electrons: the core charges are then those outside the noble-gas cores. A wfn file does
  not say the spins of its orbitals: with single or fractional occupations no Mayer bond orders.
- the norms of the blocks of the density matrix between atoms as a heat map, and the Mayer bond
  orders (in "Descriptors").
- for a file of several frames (a scan written frame after frame), a Walsh diagram: the orbital
  energies of every frame, each orbital of the first frame followed to the next frame by the
  overlaps of the orbitals over the two bases (`|c0^T S01 c1|` normalized; the pairs of largest
  overlap first), occupied orbitals solid, within 0.6 Hartree of the HOMO of the first frame; the
  page gives the smallest overlap of a matched pair (well below 1: no clear counterpart).

### Descriptors

"Compute" gives the formula, Crippen logP, the weight, hydrogen-bond donors and acceptors and the
rotatable bonds of mopt-chem (on the perceived graph), the radius of gyration, the principal
moments of inertia, the asphericity and relative shape anisotropy of the gyration tensor, the
volume inside the van der Waals surface and the solvent-accessible area (probe 1.4 Angstrom; Bondi
radii, else those of mopt-chem; 400 points per atom), and for every ring its planarity, HOMA and
the Cremer-Pople amplitude (and theta of six-membered rings), the descriptors of
[the descriptor catalogue](descriptor_catalogue.md). With a wavefunction the Mayer bond orders are
listed, else the bond orders of the perceived graph.

### Interaction regions (IGM, IGMH)

The independent gradient model (C. Lefebvre et al., Phys. Chem. Chem. Phys. 2017, 19, 17928)
compares the gradients of the atomic densities with and without their cancellation: with `g_i` the
gradient of the density of atom `i`, `dg_inter = |sum_A abs(sum_(i in A) g_i)| - |sum_i g_i|` is
the cancellation between the fragments `A`, and `dg_intra = |sum_i abs(g_i)| - |sum_A abs(sum_(i in
A) g_i)|` that within them (`abs` of every component). IGM takes the densities of the free atoms.
For H to Xe they are mopt-rs's own fits to the spherically averaged Hartree-Fock densities of the
atoms in their ground states (spin-unrestricted, all electrons, the uncontracted ANO-RCC basis,
computed with PySCF; sums of 1 to 9 positive, decreasing Slater-type terms normalized to the
number of electrons), within 1.1 % in the density and 3.0 % in its gradient over the valence
region down to 1e-3 e/Bohr^3 (4 % down to 1e-4); the script that computes and fits them is
`tools/params/fit_free_atom_densities.py`, and no parameters of other programs are used. Beyond Xe
the free atoms are single-zeta Slater functions with the exponents of Slater's rules (J. C. Slater,
Phys. Rev. 1930, 36, 57), a much coarser density (carbon: 28 % below the Hartree-Fock density at
3 Bohr), so the regions around such atoms are qualitative. IGMH (T. Lu, Q. Chen, J. Comput. Chem.
2022, 43, 539) takes the partition of Hirshfeld (*Theor. Chim. Acta* 1977,
44, 129) of the density of a wavefunction, `rho_i = w_i rho`
with the weights of these free atoms, and the gradients `grad(w_i rho)`. `--igm_atoms slater` (and
"Slater free atoms" in the page) takes the atoms of Slater's rules for every element instead, the
coarser free atoms of the first IGM of mopt-rs, to compare with results made with them; `hf`, the
fitted atoms, is the default. The page says which atoms its grid has. The surfaces of `dg_inter` (or
`dg_intra`) are coloured by `sign(lambda_2) rho` (blue attraction, green weak, red repulsion; from
central differences of the gradient on the grid).

The command computes the grid in parallel (`--igm igm` or `--igm igmh`, `--igm_spacing` 0.2
Angstrom, `--igm_margin` 2.5 Angstrom; at most 1.5 million points, the spacing grows beyond) and
puts it in the page. Other fragments need a new grid: "New grid here" computes it in the page (IGMH
when the page has the wavefunction of these atoms, else IGM). Typical values of the surface: 0.005
to 0.01 a.u. (IGM of the water dimer: largest `dg_inter` 0.057 a.u., the hydrogen bond alone at
0.01; of the formic acid dimer 0.10 a.u., both hydrogen bonds and the space between them at 0.01;
with `--igm_atoms slater` 0.053 and 0.095 a.u., the regions smaller).

#### Fragments

`--fragments` (and the first choice of the IGM row of the page) says how the atoms are put into
fragments; the command and the page take them from the same function of mopt-chem
(`groups::fragments`, on the bond graph it perceives from the geometry and the charge):

- `auto` (the default): the molecules when the structure has several, the rigid groups of a single
  molecule;
- `molecules`: atoms closer than 1.2 times the sum of their covalent radii are joined;
- `groups`: the rigid groups, the perceived bond graph cut at every single bond between two heavy
  atoms that is in no ring; every hydrogen stays with its atom, so the donor O-H of a hydroxyl
  group and the C=O of a carbonyl group that accepts its hydrogen bond are in different groups;
- `atoms`: every heavy atom with its hydrogens;
- lists of atoms from 1 (`"1-3;4-6"`, "lists:" in the page; the atoms in no list form one more).

Fragments that cut covalent bonds would show these bonds in `dg_inter`: the core of each bond as the
largest attractive region of the grid and, around it, where the curvature across the bond turns
positive, a shell of repulsion. With `--igm_density_cutoff` (the field "ρ cutoff" of the page) they
are left out in two steps: where the density is above the cutoff in a bonding region,
`sign(lambda_2) rho < -cutoff`, `dg_inter` and `dg_intra` are set to zero; and the cancellation
between the two atoms of every cut bond alone, `|abs(g_i) + abs(g_j)| - |g_i + g_j|`, is left out of
`dg_inter` (it is counted in `dg_intra`, as for a bond within a fragment). No point with `lambda_2 >
0` is set to zero, and the cancellation of the atoms of a cut bond with all the other atoms stays,
so that hydrogen bonds and steric repulsion stay. Within 0.8 Angstrom of the middles of the cut
bonds, 107, 89 and 178 points stay above 0.01 a.u. in salicylaldehyde, the enol of malonaldehyde and
2-acetylphenol (largest 0.022 to 0.026 a.u., from the other atoms), against 1154, 1124 and 1723
(largest 0.42 to 0.45 a.u.) without the cutoff. The cutoff alone would leave the shells. `auto` (the
default) is 0.1 a.u. when the fragments cut a covalent bond and nothing otherwise (separate
molecules); a positive number sets the cutoff, `off` turns both steps off. The info line of the page
and the note of the command give the mode, the covalent bonds cut, the cutoff and the number of
points it hid. The value 0.1 a.u. comes from measured densities: the smallest density of the
promolecule (the fitted free atoms) on the line between the two atoms is 0.048, 0.060 and 0.050 a.u.
for the H...O bonds of salicylaldehyde, of the enol of malonaldehyde ((Z)-3-hydroxyprop-2-enal) and
of 2-acetylphenol (UFF structures of mopt-chem turned to the hydrogen-bonded conformer), and 0.184
to 0.255 a.u. for the C-C and C-O bonds their groups cut. The cutoff lies a factor 1.66 above the
strongest of these hydrogen bonds and 1.84 below the weakest of these covalent bonds (test
`igm_of_one_molecule_with_automatic_fragments` of `crates/mopt-rs/src/cli/moledit_tests.rs`).

What `auto` shows inside one molecule: `dg_inter` between the rigid groups shows the intramolecular
hydrogen bonds as blue regions between the donor's O-H and the acceptor (IGM, spacing 0.15 Angstrom:
largest `dg_inter` of the bond 0.096 a.u. in salicylaldehyde, 0.104 in the enol of malonaldehyde,
0.098 in 2-acetylphenol, at `sign(lambda_2) rho` -0.049 to -0.059 a.u.; kept by the cutoff), the
centre of the ring the hydrogen bond closes as a red region, and steric repulsion as red regions
(1,8-dimethylnaphthalene: 351 repulsive points above 0.01 a.u. within 1.5 Angstrom of the middle of
the peri methyl carbons, largest `dg_inter` 0.027 a.u. (0.029 in the whole molecule); 23 of them
within 0.6 Angstrom of the contact of the closest hydrogen atoms, H...H 2.19 Angstrom, the same
there without the cutoff (23, largest 0.026 a.u.); without the cutoff the sphere also holds the
shells of the two cut ring C - methyl C bonds, 691 points, largest 0.102 a.u.). The covalent bonds
between the groups are left out (2 bonds and 5457 points of their cores in salicylaldehyde). `auto`
takes the rigid groups rather than the atoms because both show the hydrogen bonds and the clashes,
but `atoms` cuts every bond between heavy atoms, and the 1,3 contacts across each of them and the
centres of the rings fill the molecule with repulsive regions: points above 0.01 a.u. (attractive,
repulsive) 183 and 658 with the groups of salicylaldehyde against 183 and 1569 with its atoms, 305
and 1039 against 306 and 1954 for 2-acetylphenol, and 653 against 2836 repulsive points for
1,8-dimethylnaphthalene. Choose `atoms` to see the contacts between all heavy atoms, or lists for
fragments of your own.

`dg_intra` ("δg intra" in the page) shows the regions inside the fragments: every covalent bond
within a fragment and the contacts within it. A cutoff hides only the cores of these bonds (their
shells stay; only the cut bonds lose their pairs), so `dg_intra` is a view of the bonding inside
the fragments. Use it with the molecules of a complex, to see the bonding of each molecule beside
the intermolecular regions of `dg_inter`, or with the rigid groups, to see what a group holds
(the centre of a ring). For the interactions within one molecule take `dg_inter` between its
groups (or atoms, or lists), which is what `auto` gives a single molecule.

## The command line

```text
moledit smiles SMILES [-o FILE] [--seed N]
moledit edit OPERATION FILE [--target ATOMS] [--fragment F] [--no_caps] [--order O]
        [--center A --remove ATOMS --add F ... --geometry G --vacant N] [--frozen ATOMS] [--no_relax]
moledit relax FILE [--frozen ATOMS] [--max_iterations N]
moledit descriptors FILE [--charge Q]
moledit [FILE] [--charges gxtb|eeqbc|eeq] [--wavefunction W] [--spinors S] [--igm igm|igmh]
        [--fragments auto|molecules|groups|atoms|LISTS] [--igm_density_cutoff auto|off|X] ...
```

Atoms count from 1. `FILE` may be `smiles:SMILES` (the structure built first, with the bond graph
of the SMILES); otherwise the bond graph is perceived from the geometry with the total charge
`--charge`, as in the page. The edits are those of the page (the functions of mopt-chem, see
[the chemistry layer](chemistry.md)): `edit replace|delete|insert|contract|resize|excise|ligand`
writes `<stem>_<operation>.xyz` beside the input (or `-o`; a name ending in `.html` writes a page
with the result). `relax` writes `<stem>_uff.xyz`, `descriptors` prints the descriptors of the
panel above and writes `<stem>_descriptors.json`. Put the options after the file: `--add` takes
every word after it.

**Pipes (2.4.1).** `FILE` may be `-`: the structure comes from standard input, so that the
result of a calculation goes straight into the page or an edit. `optmain`, `ircmain` and
`nebmain` write their result there with `-print_xyz` (the optimized structure of every input,
the whole IRC path through the transition state, every image of the last chain), `freqmain`
its Molden file with the normal modes with `-print_molden`; with these options the log of the
command goes to standard error, and its files are written as always.

```bash
optmain mol.xyz -os gxtb -print_xyz | moledit -                 # the optimized structure
ircmain ts.xyz -os gxtb -print_xyz | moledit -                  # the IRC path, as frames
nebmain path.xyz -os gxtb -print_xyz | moledit -                # the last chain, as frames
freqmain mol.xyz -os gxtb -print_molden | moledit -             # the normal modes, animated
optmain mol.xyz -os gxtb -print_xyz | moledit edit replace - --target 9 --fragment methyl
```

Any xyz text goes the same way: `cat mol.xyz | moledit -` (`Get-Content mol.xyz | moledit -` in
PowerShell), lines of atoms alone included (the count and an empty comment are put in front).
The text of the pipe is saved as `moledit_stdin.xyz` (`moledit_stdin.molden` for a Molden file)
in the current directory and stands for the input: the page is `moledit_stdin_editor.html`, an
edit `moledit_stdin_<operation>.xyz`. A byte order mark, UTF-16 (as Windows PowerShell may hand
on) and CR LF are taken. An empty pipe, or one that carries a log instead of a structure (a
command run without `-print_xyz`), is refused with the reason, as is `-` without a pipe (the
terminal: the command would wait for the keyboard). Standard input is read only for `-`: the
server of MCP speaks over standard input. A reader that closes the pipe early (`| head -n 1`)
ends the writing of `-print_xyz` quietly; the files of the run are written as always.

The second line of an xyz file that `smiles`, `edit` and `relax` write is the state of the
structure, `charge multiplicity` (for example `1 1` for the pyridinium ion of `c1cc[nH+]cc1`, `0 2`
for a radical), when the structure is charged or open-shell, so that the other commands read the
charge and the multiplicity from the file. A neutral closed-shell structure keeps its comment. The
charge is that of the bond graph: of the SMILES, or the one perceived with `--charge` (else the
charge of the state line of the input). The multiplicity is `--multiplicity`, else that of the
state line of the input, where it fits the number of electrons; otherwise 1 or 2.

`--charges` puts charges of the first structure in the page: `gxtb` (Mulliken charges of the
built-in g-xTB; its orbitals go in the page as a Molden text, so that orbitals, densities and IGMH
are at hand; `--charge` and `--multiplicity` give the state), `eeqbc` (the charge model of g-xTB, no
SCF) or `eeq` (EEQ of DFT-D4).

## The groups

The groups of "Replace the side of B" and of the palette are the built-in one-port fragments of
mmff-rs 0.2.9 (Copyright (C) 2026 ss0832, GPL-3.0-or-later): each was put in place of a hydrogen
of methane by the replace operation of mmff-rs, and its atoms were taken with the direction from
its attaching atom to the carbon (`crates/mopt-rs/src/cli/moledit_fragments.json`). The page places
a group with its attaching atom on the line of the bond at the sum of the covalent radii, its bond
direction along that line, and turns it about the line (in steps of 5 degrees) to where its atoms
are farthest from the other atoms. These placements are geometric only; the edits of mopt-chem
("Edits") go on to relax the result with UFF.

## For a check in a browser

`window.moptEditor.demo` runs every feature on a built-in example and returns plain results:
`place()`, `playback()`, `smiles()`, `edits()`, `uff()`, `orbital()`, `spinors()`, `modes()`,
`charges()`, `descriptors()`, `igm()`, `igmAuto()` (the rigid groups of hydrogen-bonded
salicylaldehyde and of 1,8-dimethylnaphthalene), `walsh()`, `formats()` (a Gaussian output, a
POSCAR and a cube of the examples), `spectra()` (IR with a click on the strongest peak, Raman),
`nmr()`, `embeddedIgm()` and `all()` (most return promises). `window.moptEditor.loadFile(text, name)` reads any file of the
list above; `drawSpectrum()`, `pickPeak(x)`, `spectrum()`, `highlight()`, `modes()` and
`showVolume(set, iso, signed)` are the functions of the panels.
`window.moptEditor.ready()` loads the module and lists its requests.

The page follows molecule_editor (ss0832, https://ss0832.github.io/molecule_editor/) in what it
does with one to four atoms; it draws with the viewer of the reports of mopt-rs and needs no
library from outside.
