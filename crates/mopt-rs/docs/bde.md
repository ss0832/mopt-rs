# Bond dissociation energies (`run_bde`)

`run_bde` computes the bond dissociation energies of a molecule: the molecule and the two
fragments of every bond are optimized and analysed (vibrations and thermochemistry), and for
each bond

```
De      = E(A) + E(B) - E(AB)                  electronic energies
D0      = De + ZPE(A) + ZPE(B) - ZPE(AB)       with the zero-point energies
dH(T)   = H(A) + H(B) - H(AB)
dG(T)   = G(A) + G(B) - G(AB)
```

at the temperature and pressure of the thermochemistry.

```bash
run_bde ethanol.xyz -os gxtb
run_bde ethanol.xyz -os gxtb -bonds 1-2 3-9 -heterolytic -temp 298.15 -press 101325
run_bde o2.xyz -os gxtb -fragment_spin ground
```

## Settings

`run_bde` takes every option of `optmain`: they set the calculator (`-os`, `-xtb`, `-pyscf`,
...), the state of the molecule (`-elec`, `-spin`, or the line `charge multiplicity` of the
file), the optimizations (`-opt`, `-tcc`, ...), and the thermochemistry (`-temp` in K, `-press`
in Pa, `-freq_corr` and `-freq_cutoff`, as `freqmain` takes them). The state of the molecule is
`-spin`, else `-unpaired` (the unpaired electrons), else the line of the file. Options that name
atoms of the molecule are refused: the constraints (`-fix`, `-pc`, ...), the bias potentials
(`-ma`, `-ubias`, `-pull`, `-af`, ...) and the ONIOM layers, since the fragments number their
atoms otherwise (optimize such species with `optmain`). Its own options:

| Option | Default | Meaning |
|---|---|---|
| `-bonds` | `all` | the bonds: every bond of the bond graph (within 1.2 times the sum of the covalent radii), or pairs of atoms from 1 as `i-j` |
| `-heterolytic` | off | the heterolytic cleavages of every bond as well |
| `-fragment_spin` | `ground` | the spin of the fragments: `ground` (the spin of lowest energy, below) or `lowest` (a singlet or a doublet) |
| `-o` | `bde_result` | the run directory |

## What is computed

- **The bonds.** A bond in a ring does not cut the molecule in two; it is left out with a
  note. A molecule of several parts (a bond graph of several parts) is refused. Bonds whose
  fragments are the same species (the colour of their bond graphs, with the handedness of
  tetrahedral centres and the configurations of double bonds, and the charge) are one line of
  the table, with the equivalent bonds listed: the six C-H bonds of ethane are one line, and
  so are the two heterolytic cleavages of its C-C bond (CH3+ and CH3- either way round).
- **The cleavages.** A cleavage is given by the charges of the two fragments. Without
  `-heterolytic`, the charge of the molecule goes to either fragment: one cleavage,
  `homolytic`, for a neutral molecule (one electron of the bond on each fragment), and two for
  a charged one, named by the charges (`charges +1/0` and `charges 0/+1`: the cation of CH4
  gives H+ + CH3 and H + CH3+, whatever the order of its atoms). `-heterolytic` adds one pair
  of electrons more on either fragment of those: `heterolytic (+/-)` (the fragment of the first
  atom of the bond the cation) and `heterolytic (-/+)` for a neutral molecule, and the charges
  one higher and one lower for a charged one (`charges +2/-1`, `charges -1/+2`). A cleavage
  that would leave a fragment with fewer than no electrons (H with charge +2) is left out with
  a note.
- **The spin of the fragments.** A dissociation energy is defined with the fragments in their
  ground states. With `-fragment_spin ground` (the default) every fragment is computed in the
  lowest spin (a singlet for an even number of electrons, a doublet for an odd one) and then
  with two, four, ... more unpaired electrons, while the energy of the optimized fragment goes
  down (four pairs at most), and the spin of lowest energy is taken: O and CH2 triplets, N
  quartets; the note says which fragments changed and by how much. A spin the calculator
  cannot take (six unpaired electrons of N in the four valence orbitals of g-xTB) ends the
  search, with a line in `mopt.log`. It costs one more optimization per fragment (one more
  single point for an atom): ethanol 4.8 s against 2.4 s with g-xTB. With `-fragment_spin
  lowest` a fragment keeps the lowest spin: the same for the radicals of single bonds of a
  closed-shell molecule (CH3, OH, H: the eight bonds of ethanol give the same numbers), at half
  the cost, but not for the fragments of multiple bonds or of a radical (the O atoms of O2 as
  singlets: 235.5 kcal/mol for O2 with g-xTB, against 116.3 with `ground` and 119 measured).
  The molecule keeps the state it is given.

  The method's own errors stay: g-xTB puts triplet CH2 about 11 kcal/mol too low, so the C=C
  bond of ethylene comes out at 152.6 kcal/mol with `ground` (174 measured); the 172.5 of
  `lowest` is closer only because two errors cancel.
- **Each species once.** Every species is computed once, however many bonds it belongs to. A
  single atom is not optimized; its thermochemistry is that of a free atom.
- **Saddle points.** A species whose optimization ended at a saddle point (imaginary modes in
  its analysis: a structure with symmetry, such as CH4+ started from a regular tetrahedron,
  or a radical cut from a symmetric conformation) is displaced along its imaginary mode and
  optimized and analysed again, while imaginary modes remain, by 0.1, 0.3 and 0.5 Angstrom
  for the atom that moves most. These optimizations take the tight criteria and the mode kill
  of `optmain` (`-tcc`, `-mode_kill`): with the criteria given, a soft torsion is within them
  again near the saddle point. A structure lower in energy replaces the one before, and the
  note gives the energy gained. The spin of a fragment is chosen before this.
- **The checks.** A species that still has imaginary modes, whose optimization did not
  converge, or whose bonds (within 1.2 times the sum of the covalent radii) changed in its
  optimization is listed in the notes; its energies are those of the structure it ended at.

## Files

| File | Contents |
|---|---|
| `bde.csv` | one line per bond and cleavage: the bond, the equivalent bonds (separated by spaces), the cleavage, the two fragments (label, formula, charge, multiplicity), `De`, `D0`, `dH`, `dG` in kcal/mol |
| `species.csv` | every species: formula, charge, multiplicity, electronic energy, zero-point energy, enthalpy, Gibbs free energy (Hartree), imaginary modes, convergence, structure file (relative to the run directory) |
| `bde_report.html` | the molecule and the two tables on one page: click a bond of the molecule (or in the table) for its dissociation energies, drag to turn the molecule |
| `species/` | the starting and optimized structures (`F1_m4`: a fragment with another spin; `F1_d1`: displaced from a saddle point) |
| `mopt.log` | what was done, the energies of every bond, the notes |

The run directories of the optimizations and of the vibrational analyses are those `optmain`
and `freqmain` make for the structures of `species/`, in the dated directory of the run
(`YYYY_MM_DD/.../species/F1_start_OPT_...`, `F1_FREQ_...`).
