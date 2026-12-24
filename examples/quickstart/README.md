# Inputs of the quick start

The structure files and `config_autots_run_xtb_test.json` in this directory are the inputs
of the examples in the README of MultiOptPy, taken unchanged from the directory `test/` of
MultiOptPy 1.21.2 (by ss0832, the author of mopt-rs; GPL-3.0-or-later). `config_autots_builtin.json` is that settings file with the engine built
into mopt-rs (`"othersoft": "gfn1xtb"` in place of `"usextb": "GFN2-xTB"`) and another
work directory.

| File | What it is |
|---|---|
| `SN2.xyz` | fluoromethane and hydroxide (charge -1, in its second line) |
| `aldol_rxn.xyz` | acetaldehyde and the enol of acetaldehyde |
| `aldol_rxn_PT.xyz` | a guess of a transition state of the aldol system |
| `aldol_rxn/` | 17 structures along a path of the aldol reaction |
| `ieip_test/` | HCN and HNC |
| `s8_for_confomation_search_test.xyz` | an S8 ring |

The directories below were made for mopt-rs 2.2.0 (they are not in MultiOptPy):

| Directory | What it is | Source |
|---|---|---|
| `mapper_lj7/` | seven argon atoms and the settings of `run_mapper` for the built-in `lj` | the cluster of `docs/source/mapper.md` |
| `mapper_hcn/` | settings of `run_mapper` for `ieip_test/hcn_A.xyz` with the built-in GFN1-xTB | made for this page |
| `automecp/` | methylene and the settings of `run_automecp` (PySCF, HF/STO-3G) | made for this page |
| `etmain/pentadiene_anion.xyz` | 1,4-pentadiene radical anion (donor, bridge, acceptor in one molecule) | the example of `docs/source/electron_transfer.md` |
| `etmain/ethylene_dimer_3.5.xyz` | two ethylene molecules 3.5 Angstrom apart | HAB11 (A. Kubas et al., J. Chem. Phys. 2014, 140, 104105) |
| `etmain/ferrocene_pair.xyz`, `etmain/vanadium_hexaaqua_pair.xyz` | pairs of metal complexes for the hop of a charge (idealised structures; the run optimizes each complex in both charges) | built for this page; self-exchange of metal complexes is the subject of A. Mutsuji, K. Saita, S. Maeda, RSC Adv. 2023, 13, 32097 |
| `biasopt_lj7/` | three minima and three transition states of the argon cluster and the settings of `run_biasopt` with a kinetic objective, from the energies and (`settings_free_energy.json`) from the Gibbs free energies | stationary points of the run of `mapper_lj7/` |
| `biasopt_pd/` | Pd(BiCl3) with allyl bromide: the pi complex, the transition state of the oxidative addition, and the allyl complex (g-xTB through `gxtb-rs-python`), and the settings of `run_biasopt` with BiCl3 as a virtual ligand | found with mopt-rs for this page; the virtual-ligand strategy is that of W. Matsuoka, Y. Harabuchi, S. Maeda, ACS Catal. 2022, 12, 3752 |
| `biasopt_descriptors/` | the chair of cyclohexane and benzene (minima of the built-in g-xTB) and the settings of `run_biasopt` with differentiable descriptors: a bias on the Cremer-Pople `theta` and the angle as the objective, a force on the bond alternation and HOMA as the objective | built from SMILES with `moledit smiles` and optimized with `optmain -os gxtb -tcc` for mopt-rs 2.4.1 |

The directories below were made for mopt-rs 2.4.0:

| Directory | What it is | Source |
|---|---|---|
| `model_surfaces/` | starting points and settings on surfaces of two variables: the Müller-Brown surface (a minimum, a saddle point, `run_mapper` with ADDF), the two minima of LEPS with a harmonic oscillator (`run_autots`), the six-hump camel function (`run_mapper`) | made for this page; the surfaces as cited in `docs/source/running.md` |
| `autots_hcn/` | settings of `run_autots` for HCN and HNC (`ieip_test/`) with each of the two-point methods `ds_afir`, `gsm`, `fsm`, `ieip`, `idpp`, `geodesic` (built-in g-xTB) | made for this page |
| `mapper_c8h10/` | cycloocta-1,3,5-triene and cis-bicyclo[4.2.0]octa-2,4-diene (minima of the built-in g-xTB with the same numbering) and the settings of `run_mapper` with the growing string | built from their SMILES for this page |
| `mapper_entrance/` | NH3 and HCHO apart, and settings of `run_mapper` that place them in contact (`entrance_structures`) | made for this page |
| `mapper_states/` | N2O (bent a little) and HNO, and settings of `run_mapper` with the singlet and the triplet (crossing points; transition states for HNO) | made for this page |
| `automecp/o2_ethylene.xyz`, `automecp/o2_benzene.xyz` | triplet O2 with ethylene and with benzene, and the settings of `run_automecp` (built-in g-xTB) | made for this page |

Made for mopt-rs 2.5.0:

| Directory | What it is | Source |
|---|---|---|
| `constraints_nullspace/` | ethanol, butane and ammonia (from SMILES with `moledit smiles`, UFF), the transition state of HCN and HNC and ethanol with its carbon atoms fixed (both optimized with the built-in g-xTB), and HNO (a guess), for the two ways of keeping hard constraints (`-constraint_method projection` and `nullspace`) | made for this page |

Also made for this page: `mapper_claisen/` (allyl vinyl ether) and `extended_afir/`
(ammonia and ethane, for pushes on coordinates other than distances), both for mopt-rs 2.5.0.

Made for mopt-rs 2.6.0:

| Directory | What it is | Source |
|---|---|---|
| `mapper_oniom_water/` | allyl vinyl ether (g-xTB) among ten water molecules (GFN-FF) and the settings of `run_mapper` with ONIOM | made for this page |
| `mapper_benzene_crystal/` | four benzene molecules in the cell of the crystal and the settings of `run_mapper` with a variable cell (GFN-FF) | made for this page |
| `mapper_mgo_wgs/` | water and carbon monoxide on a cluster of MgO(100), Mg9O9 with its lower layer fixed (atoms 1 to 9), and the settings of `run_mapper` (built-in g-xTB) | made for this page: the ideal lattice (Mg-O 2.105 Angstrom) with the molecules placed over it |
| `model_ligand/` | PMe3 and PF3 (`learn.json`), and Pd(PH3) with chlorobenzene (the pi complex and the transition state of the oxidative addition, built-in g-xTB) with the settings of `run_biasopt` for a model ligand (`settings.json`) | built for this page |
| `eda/` | the water dimer and a guess of the transition state of butadiene and ethylene, for `edamain` and `-eda` | made for this page |

The commands that use them are in the README at the top of the repository and, with what
each run did, in `docs/source/quickstart.md`.
