# Electronic descriptors (`run_descriptors`, `-descriptors`)

`run_descriptors` computes, for a structure, the descriptors of its electronic structure that
are used to compare reactivity and to describe molecules for models: the frontier orbitals, atomic
charges, bond orders, and from single points of the systems with one electron more and one less
the global descriptors of conceptual DFT and the condensed Fukui functions. It works with any
calculator that hands out its orbitals (the built-in g-xTB, GFN0-xTB and GFN1-xTB; PySCF and Psi4
through the Python package; tblite without the atoms of its atomic orbitals, see below), with any
program through the Molden or fchk files it writes (below: from files, or after every calculation
of a program run through ASE); what a calculator cannot give is left out with the reason, and the
rest is computed.

```bash
run_descriptors mol.xyz -os gxtb
run_descriptors radical.xyz -os ugxtb -spin 2
run_descriptors mol.xyz -func b3lyp -bs def2-svp       # PySCF, from the Python package
optmain mol.xyz -os gxtb -descriptors                  # at the final structure
freqmain mol.xyz -os gfn1xtb -descriptors              # at every input
```

`run_descriptors` takes the options of `optmain` that describe the calculator (`-os`, `-func`,
`-bs`, `-calc_opt`, `-elec`, `-spin`, `-u`); the charge and the multiplicity may also come from
the second line of the xyz file. Every input gets a run directory `<date>/<stem>_DESC_<timestamp>/`
with the files below and `mopt.log`. With `-descriptors`, `optmain` and `freqmain` write the same
files into their run directory, with the calculator of the run.

## What is computed

`S` is the overlap of the atomic orbitals, `P^a`, `P^b` the spin densities (a closed shell:
`P^a = P^b = P/2`), `P = P^a + P^b`.

| Quantity | Formula | Source |
|---|---|---|
| HOMO, LUMO, gap | highest occupied and lowest empty orbital of all spins (RO: the singly occupied orbitals are occupied; G: the spinors) | the orbitals |
| Mulliken charges | `q_A = Z_A - sum_{mu in A} (PS)_mu,mu` | Mulliken, J. Chem. Phys. 1955, 23, 1833 |
| Loewdin charges | `q_A = Z_A - sum_{mu in A} (S^1/2 P S^1/2)_mu,mu` | Loewdin, J. Chem. Phys. 1950, 18, 365 |
| EEQ-BC charges | the charges of the q-vSZP basis of the structure (g-xTB only) | g-xTB |
| Mayer bond orders | `B_AB = 2 sum_s sum_{mu in A, nu in B} (P^s S)_mu,nu (P^s S)_nu,mu` | Mayer, Chem. Phys. Lett. 1983, 97, 270; open shells: Mayer, Int. J. Quantum Chem. 1986, 29, 73 |
| Wiberg bond orders | `W_AB = 2 sum_s sum_{mu in A, nu in B} ((S^1/2 P^s S^1/2)_mu,nu)^2` (Loewdin basis) | Wiberg, Tetrahedron 1968, 24, 1083 |
| ionization potential | `IP = E(N-1) - E(N)` (vertical) | |
| electron affinity | `EA = E(N) - E(N+1)` (vertical) | |
| chemical potential | `mu = -(IP + EA)/2` | Parr, Donnelly, Levy, Palke, J. Chem. Phys. 1978, 68, 3801; Parr, Yang, Density-Functional Theory of Atoms and Molecules (1989) |
| hardness | `eta = IP - EA` (Parr and Pearson, J. Am. Chem. Soc. 1983, 105, 7512, defined half of it) | Parr, Yang (1989) |
| electrophilicity | `omega = mu^2 / (2 eta)` | Parr, Szentpaly, Liu, J. Am. Chem. Soc. 1999, 121, 1922 |
| condensed Fukui functions | `f+_A = q_A(N) - q_A(N+1)`, `f-_A = q_A(N-1) - q_A(N)`, `f0_A = (f+_A + f-_A)/2` (Mulliken populations) | Yang, Mortier, J. Am. Chem. Soc. 1986, 108, 5708 |
| dual descriptor | `Df_A = f+_A - f-_A`: positive where the site takes electrons, negative where it gives them | Morell, Grand, Toro-Labbe, J. Phys. Chem. A 2005, 109, 205 |

`N` is the structure as given; `N - 1` and `N + 1` are the same structure with the charge one
higher and one lower and one unpaired electron less than `N` where `N` has any, one otherwise (a
closed-shell singlet gives two doublets, a doublet two singlets, a triplet two doublets). Each of
the three gets a calculator of its own with the name and options of the run; `rgxtb`, which refuses
open shells, gives the ions to `ugxtb`, and PySCF and Psi4 take an open shell unrestricted
themselves. The log names the state, the calculator and the energy of each.

## What each quantity needs from the calculator

| Quantity | Needs |
|---|---|
| IP, EA, `mu`, `eta`, `omega` | the energies of the three systems from a self-consistent electronic structure (not the built-in force field and model potentials, which have no electrons, nor GFN0-xTB, which is not self-consistent; from 2.4.1) |
| HOMO, LUMO, gap | the orbitals (`Calculator::orbitals`; in Python `Engine.orbitals`) |
| Mulliken and Loewdin charges | the orbitals, the atom of every atomic orbital (`atom_of_ao`), and the electrons of the neutral atoms in the atomic orbitals, `Z_A` |
| bond orders | the orbitals and the atoms of the atomic orbitals; collinear spins (not the spinors of `ggxtb`) |
| Fukui functions, dual descriptor | the orbitals and the atoms of the atomic orbitals of the three systems |
| EEQ-BC charges | the built-in g-xTB |

`Z_A` is what the calculator says (`reference_electrons`: g-xTB the reference occupations of its
shells, PySCF and Psi4 the nuclear charges less the electrons of effective core potentials);
otherwise the atomic numbers where the orbitals hold all electrons, or the electrons outside the
noble-gas cores where they hold those (GFN0-xTB, GFN1-xTB), and nothing is guessed beyond that. As
of 2.4.0 the built-in g-xTB, GFN0-xTB and GFN1-xTB, PySCF (R, U and RO; not its GHF) and Psi4 give
everything they can; tblite gives its orbitals without the atoms of its atomic orbitals (frontier
orbitals and the global descriptors); dxtb gives energies alone (the global descriptors). The
built-in GFN-FF and model potentials give none of these (their energies of the ions are not those of
one electron less and more: 42 eV for the IP of water with GFN-FF in 2.4.0), and GFN0-xTB no IP and
EA (its energies of the ions take the charge through the EEQ electrostatics fitted to neutral
molecules: 52 eV and -32 eV for water); `descriptors_missing.txt` says so. A Python engine adds `"atom_of_ao"` and `"reference_electrons"` to its orbitals to
give the rest.

The generalized reference (`ggxtb`) has every descriptor but the bond orders, whose formulas are
those of collinear spins; its Loewdin charges are those of the charge density.

## From the files of any program (Molden, fchk)

With a program that mopt-rs does not run itself, or a calculation already done, the orbitals come
from its files:

```bash
run_descriptors mol.fchk                                        # N only
run_descriptors mol.fchk -wfn_minus cation.fchk -wfn_plus anion.fchk -desc all
run_descriptors mol.molden -wfn_minus cation.molden -wfn_plus anion.molden
```

An input that is a Molden or fchk file (`.molden`, `.molf`, `.fchk`, `.fch`) is the structure and
the orbitals of `N`; `-wfn_minus` and `-wfn_plus` name the files of the same structure with one
electron less and one more. No calculator is run. The overlap of the atomic orbitals is computed
from the basis of the file (spherical and Cartesian functions, every atom its own shells), so the
charges, bond orders, delocalization and ring indices, the descriptors of the charges and the
orbital energies, and (from the same basis) the dipole, quadrupole and potential at the nuclei are
those of the orbitals of the file, whatever program wrote it. The state is that of the file (fchk
`Charge`, `Multiplicity`; a Molden file: charge 0 and the multiplicity of its occupations) unless
`-elec`/`-spin` give it.

- **Energies**: IP, EA, `mu`, `eta`, `omega` need the total energies of the three systems: an fchk
  file has them (`Total Energy`); a Molden file has none, and they are then left out with that
  reason (the Fukui functions, from the populations, are still computed).
- **The electrons of the neutral atoms** (the zero of the charges) come from the file: the
  `Nuclear charges` of fchk (lower than the atomic numbers by the electrons of effective core
  potentials), or the nuclear charges a Molden file writes in its column of atomic numbers (PySCF
  does: a number smaller than that of the element by the core of an effective core potential).
  Otherwise the atomic numbers are taken only when the electrons of the orbitals are all those of
  the atoms at the charge of the structure; if not (an effective core potential the file does not
  mention), the charges are refused with the reason and nothing is guessed.
- The files of the ions must hold one electron less and one more than that of `N`, and the atoms
  of every file must be those of the input at the same positions (to 1e-3 Bohr): a program that
  turns the molecule into its own orientation (Gaussian without `nosymm`) writes another frame.
- Every function of the file is taken as of norm one, as the formats define them. Loewdin charges
  depend on this (Mulliken charges and Mayer bond orders do not): PySCF's own Cartesian functions
  are not all of norm one, and its Loewdin charges computed in them differ from those of the
  normalized functions by up to 0.053 e for formaldehyde RHF/6-31G* (Cartesian d).
- No gradients of the electronic descriptors (`-desc_gradients` gives those of the geometric ones
  and says why): there are no orbitals of displaced structures. The orbital reader below gives
  them.
- wfn and wfx files are not taken here: they have no contracted basis, and charges in their
  primitives would not be those of the calculation ([moledit](moledit.md) shows them).

## The orbitals of a program run through ASE (`orbital_reader`)

A program run through ASE (`-os orca`, `-os gaussian`, ... or any `ase:module:Class`) hands out
its orbitals when a reader is named:

```bash
run_descriptors mol.xyz -os ase:my_program:Calc -calc_opt orbital_reader=molden:*.molden -desc all
run_descriptors mol.xyz -os gaussian -calc_opt orbital_reader=my_reader:fchk_of -desc_gradients -desc dipole
```

- `orbital_reader=molden:PATTERN` or `fchk:PATTERN`: after every calculation, the newest file
  matching `PATTERN` in the directory of the calculator;
- `orbital_reader=module:function`: `function(calculator, structure)` returns the path of a Molden
  or fchk file (for example after running `orca_2mkl` or `formchk` on what the program wrote), a
  mapping `{"wavefunction": text, "name": name}`, or the arrays of `Engine.orbitals`.

The text goes to the same reader as the files above, with the same checks (the electrons of the
atoms from the file, the atoms at the positions of the structure, the number of electrons of the
state). Every calculator the descriptors need (`N`, `N - 1`, `N + 1`, and with `-desc_gradients`
every displaced structure of the central differences) reads its own orbitals, so all the
descriptors of a built-in calculator are there.

## Files checked

| File | Written by | Checked |
|---|---|---|
| Molden, spherical (def2-SVP), its cation and anion | PySCF 2.15.1 (`pyscf.tools.molden`) | against PySCF: charges, Mayer, HOMO/LUMO, dipole, quadrupole, potential at the nuclei, Fukui functions (`tests/descriptors_files.rs`) |
| Molden, Cartesian d (6-31G*) | PySCF 2.15.1 | the same |
| Molden, UHF doublet | PySCF 2.15.1 | the same |
| Molden, effective core potential on I | PySCF 2.15.1 | the same (its nuclear charges in the column of atomic numbers) |
| fchk, the same four calculations | `tools/golden/wavefunction_files_pyscf.py` from PySCF, after Gaussian's description | the same, with the energies (IP, EA); not files of Gaussian: the order and signs of its pure functions and the normalization of its Cartesian ones are our reading of the description |
| Molden through `orbital_reader=molden:*.molden` | PySCF behind an ASE calculator | charges of PySCF, Fukui functions, the dipole and its central differences (`tests/test_program_orbitals.py`) |
| Molden, g-xTB | mopt-rs | the existing tests of moledit |

The largest differences from PySCF's own numbers (Mulliken and Loewdin charges in e, dipole,
quadrupole and potential at the nuclei in a.u.): 1.3e-13 from the Molden files, 2.1e-8 from the fchk
files (whose reals have the nine digits of E16.8); Mayer bond orders and the Fukui functions within
1e-6, HOMO and LUMO within 1e-7 Hartree, IP and EA from the fchk energies within 1e-8 Hartree (the
bounds of the test).

No file of Gaussian, ORCA, Psi4, Q-Chem, Turbomole or another program was at hand: their files are
read as their descriptions say, unchecked.

## Files

- `descriptors_global.csv`: `quantity,hartree,ev` for `energy_N`, `energy_N_minus_1`,
  `energy_N_plus_1`, `homo`, `lumo`, `gap`, `ionization_potential`, `electron_affinity`,
  `chemical_potential`, `hardness`, `electrophilicity` (the rows that were computed).
- `descriptors_atoms.csv`: `atom,element,mulliken,lowdin,eeqbc,f_plus,f_minus,f_zero,dual` (atoms
  from 1; an empty cell where the quantity was not computed).
- `descriptors_bonds.csv`: `atom_a,element_a,atom_b,element_b,mayer,wiberg` for the pairs with a
  Mayer or Wiberg bond order of at least 0.05.
- `descriptors_missing.txt`: what was not computed, and why (only where something was not).

The log has the same numbers (energies in eV there).

Formaldehyde with `gxtb` (the test `the_descriptors_of_formaldehyde`): Mayer and Wiberg bond orders
of the C=O bond between 1.6 and 2.4 and of C-H between 0.7 and 1.2, the charges summing to zero, `f+`
and `f-` summing to one electron each, and `f+` larger on the carbon atom than on a hydrogen atom.

## More descriptors (`-desc`)

`-desc` adds the descriptors of the crate `mopt-descriptors` ([Descriptor
catalogue](descriptor_catalogue.md)): the geometry of rings (planarity, HOMA and its EN/GEO parts,
Julg's and Bird's indices, bond length alternation, Cremer-Pople puckering), substituents, pi
stacking, CH-pi, cation-pi, metal-ring contacts, pyramidalization, the solvent-accessible area of
each face of a ring, the steric size of ligands and substituents (cone angle, solid cone angle,
percent buried volume, Sterimol), and further electronic descriptors from the orbitals (spin
populations, delocalization indices, I_ring, MCI, AV1245, AVmin, PDI, FLU, dipole and quadrupole
moments, the electrostatic potential at the nuclei), and descriptors of the molecule as a whole
(classes `constitutional`, `topological`, `autocorrelation`, `bcut`, `shape`, `morse`, `rdf` from
the structure; `electronic-autocorrelation`, `electronic-bcut`, `electronic-morse`, `cpsa`,
`charge-statistics`, `reactivity` from the charges, Fukui functions and orbital energies);
`-desc_gradients` adds their gradients in the coordinates. Without `-desc` the files are those
above. The descriptors of the graph and the structure need no orbitals, but `run_descriptors`
runs the calculator as always (a cheap one, `-os gfnff`, when only those are wanted).

```bash
run_descriptors mol.xyz -os gxtb -desc geometry electronic
run_descriptors complex.xyz -os gxtb -desc sterics -desc_gradients
run_descriptors mol.xyz -os gfnff -desc constitutional topological autocorrelation bcut shape morse rdf
run_descriptors mol.xyz -os gxtb -desc cpsa charge-statistics reactivity electronic-autocorrelation
run_descriptors mol.xyz -desc list                     # the registry of the descriptors
```

| Option | Default | Meaning |
|---|---|---|
| `-desc` | none | names, classes (`ring`, ..., `constitutional`, `topological`, `autocorrelation`, `bcut`, `shape`, `morse`, `rdf`, `electronic-autocorrelation`, `electronic-bcut`, `electronic-morse`, `cpsa`, `charge-statistics`, `reactivity`), or `geometry`, `sterics`, `electronic`, `all`; `list` prints the registry |
| `-desc_rings` | `auto` | the rings, each in its order (`1-6;7,8,9,10,11,12`); auto: those of the bond graph |
| `-desc_on` | none | a descriptor on given atoms, `NAME:ATOMS;ATOMS;...` |
| `-desc_sterimol` | none | bonds `A-B` for Sterimol (the substituent on the side of B) |
| `-desc_param` | none | parameters `NAME=VALUE` or `DESCRIPTOR.NAME=VALUE` in atomic units |
| `-desc_gradients` | off | the gradients: exact for the geometric ones, central differences for the electronic ones |
| `-flu_ref` | none | reference delocalization indices of FLU, `C-C=1.39` |

The files are `descriptors_extended.csv` and `descriptors_extended.json` (and
`descriptors_gradients.csv`), described in the catalogue.

From Rust: the formulas are in the crate `mopt-descriptors` (`electronic`: populations, bond
orders, delocalization and ring indices, moments; `geometry`, `sterics`, `surface`: the geometric
ones); `analysis::descriptors` turns the orbitals of a calculator into its matrices
(`lowdin_populations`, `bond_orders`, `delocalization_matrix`, `spin_populations`,
`GlobalDescriptors`, `condensed_fukui`); `workflow::descriptors::descriptors` takes any registry
and calculator, `workflow::descriptors_extended` the descriptors of `-desc`, and the command is
`cli::descriptors`. The descriptors of the molecule as a whole are in the crate as well
(`graph_eval::GraphCalculator` on a `graph::MolGraph`, which
`analysis::geometric_descriptors::molecular_graph` builds from a structure; `shape_indices`,
`radial`, `cpsa`, `reactivity`; the registry entries in `registry_molecular`).
