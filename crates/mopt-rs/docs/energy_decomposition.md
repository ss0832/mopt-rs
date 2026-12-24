# Energy decomposition (EDA)

`edamain` divides the energy of a structure made of fragments, or of every structure of a
trajectory: a transition state, a complex, any structure that is no minimum, the path of an IRC.
`-eda` of `optmain` and `ircmain` runs the same analysis at the end of a run; it is off unless it
is given.

```bash
edamain ts.xyz -os gxtb -eda 1-6 7-16
edamain irc_combined_path.xyz -os gxtb -eda auto -eda_dist 1,7 4,10
optmain guess.xyz -os gxtb -order 1 -fc 5 -eda 1-6 7-16
ircmain ts.xyz -os gxtb -eda auto
```

## What is computed

**Distortion and interaction** (also called the activation strain model), with every calculator:

```text
dE(x)        = E(x) - sum_i E_i(relaxed)           = dE_strain(x) + dE_int(x)
dE_strain(x) = sum_i [ E_i(as in x) - E_i(relaxed) ]
dE_int(x)    = E(x) - sum_i E_i(as in x)
```

`E_i(as in x)` is the energy of fragment `i` alone with the geometry it has in the structure `x`.
`E_i(relaxed)` is that of the fragment optimized alone, from the structure of the path in which it
is lowest (`-eda_reference relaxed`, the default). `-eda_reference first` counts from the first
structure of the path, and `none` leaves the distortion out.

**The parts of the interaction**, with the built-in g-xTB (`gxtb`, `rgxtb`, `ugxtb`, `rogxtb`,
`ggxtb`). The functional of the whole structure is evaluated for three states:

1. *frozen*: every fragment keeps the orbitals of its own SCF, `P = P_A + P_B`;
2. *orthogonal*: the same occupied orbitals, made orthogonal to each other, in one determinant;
3. *relaxed*: the SCF of the whole structure.

| Part | What it is |
|---|---|
| electrostatic | the charge terms of first to fourth order and the multipoles, from the fragments alone to the frozen state |
| exchange-repulsion | all other terms without the dispersion up to the frozen state, and everything but the dispersion from the frozen to the orthogonal state |
| orbital | everything but the dispersion from the orthogonal to the relaxed state: polarization and charge transfer (never positive when the dispersion term does not work against it) |
| dispersion | both dispersion terms, from the fragments alone to the relaxed state |

The four parts add up to `dE_int` to rounding, for every reference (R, U, RO and G). `eda.csv`
also lists the charge that the relaxation moved to each fragment.

How much each part gets depends on the scheme, and here also on how the tight-binding model
divides its energy into terms: its repulsion term, for example, holds much of what a decomposition
of a DFT energy calls Pauli repulsion, and its zeroth-order term part of the electrostatics of
neutral atoms. Compare the parts between similar structures computed in the same way (along a
path, over a series of ligands), not with the numbers of another scheme.

Every fragment is computed in its own basis; no counterpoise correction is made. With a
calculator of small basis sets the interaction then includes the basis set superposition error.

## Fragments

- `-eda 1-6 7-16`: one list of atoms per fragment, two or more; every atom is in one of them.
- `-eda auto` (the default of `edamain`): the molecules of the structure by its bonds; for a path
  those of the first structure, or of the last where the first is a single molecule.
- `-eda_charges 1 -1`: their charges; needed for a charged structure.
- `-eda_mults 2 -2`: their multiplicities. A negative one has its unpaired electrons in beta
  spin, so that two radicals pair to a singlet. By default every fragment has its lowest spin,
  with the open shells paired to the spin of the structure.

Charges and spins must add up to those of the structure. Constraints and bias potentials of the
run do not enter: the energies are those of the calculator. ONIOM, excited states, functions of
several states (`-mf`), a variable cell and settings of g-xTB that name atoms (`caps`,
`eeqbc_fragments`, `spin_texture`) are refused.

## Files

In the run directory (`<date>/<name>_EDA_<time>/`, or `eda/` of the run of `optmain` and
`ircmain`):

| File | Content |
|---|---|
| `eda.csv` | one line per structure: arc length (mass-weighted; from the highest structure for `ircmain`, from the first otherwise), energy, distortion of every fragment, interaction, its parts (kcal/mol), charge shifts (e), the distances of `-eda_dist` (Angstrom) |
| `eda_terms.csv` | every term of the energy in every state (g-xTB) |
| `fragment_1.xyz`, ... | what the distortion is counted from |
| `eda.svg`, `eda_parts.svg` (and `.png`) | the curves along a path |

`-eda_every N` takes every `N`-th structure of a long path; the first, the last and the highest
are always taken.

From Python: `mopt_rs.eda.run_edamain([...])` runs the command and returns the numbers, and
`mopt_rs.eda.decompose(...)` analyses structures given as arrays.

## References

- S. Nagase, K. Morokuma, *J. Am. Chem. Soc.* **1978**, *100*, 1666,
  [doi:10.1021/ja00474a005](https://doi.org/10.1021/ja00474a005): deformation and interaction
  along a reaction path.
- F. M. Bickelhaupt, *J. Comput. Chem.* **1999**, *20*, 114; D. H. Ess, K. N. Houk, *J. Am. Chem.
  Soc.* **2007**, *129*, 10646, [doi:10.1021/ja0734086](https://doi.org/10.1021/ja0734086); F. M.
  Bickelhaupt, K. N. Houk, *Angew. Chem. Int. Ed.* **2017**, *56*, 10070,
  [doi:10.1002/anie.201701486](https://doi.org/10.1002/anie.201701486): the activation strain and
  distortion/interaction models.
- K. Kitaura, K. Morokuma, *Int. J. Quantum Chem.* **1976**, *10*, 325,
  [doi:10.1002/qua.560100211](https://doi.org/10.1002/qua.560100211); T. Ziegler, A. Rauk, *Theor.
  Chim. Acta* **1977**, *46*, 1, [doi:10.1007/BF02401406](https://doi.org/10.1007/BF02401406): the
  states of the decomposition.
