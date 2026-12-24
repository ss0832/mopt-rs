# The settings file of `run_mapper`

`run_mapper` reads its settings from one JSON file (`-cfg config.json`; `./config.json` when
`-cfg` is not given). This page lists every key of that file: the blocks and the stages of a
job they belong to, how the command line goes over the file, the spellings that are taken, two
examples, and a table of every key with its type, default and meaning. What the mapper does
with the settings is told in [mapper.md](mapper.md); the options of the command line are in
[cli_reference.md](cli_reference.md#run_mapper). The files of `run_autots` and `run_automecp`
have pages of their own: [settings_autots.md](settings_autots.md) and
[settings_automecp.md](settings_automecp.md).

`crates/mopt-rs/src/cli/settings_docs_tests.rs` compares the tables of this page with the keys
the code reads (it fails with the names of the keys that one of them lacks) and runs every
example below through the reader of the command.

## The structure of the file

The file is one JSON object. Its blocks, and the stages of a job each one sets:

| Block | Stage | Read as |
|---|---|---|
| `mapper_settings` | the run: the way of exploring (`method`), the choice of the next minimum, the identity of the nodes, the pushes of `afir_ts`, the jobs at the same time, the kinetics, the states, the report | the keys of the tables below; `method_KEY` the settings of the method |
| `step1_settings` | step 1: the optimizations with an AFIR push (the pairs of `afir_ts`, the paths towards crossing points); and the surface of the whole run (the calculator and its settings, the charge and multiplicity, the solvent, ONIOM, the cell), which steps 3 and 4 and `ts_conformer_settings` take where they do not set it | the long option names of `optmain` |
| `step2_settings` | step 2: the chain relaxation of the paths of step 1 (`afir_ts` with `method_relax`, `neb` or `dmf`), and the chains of `idpp` and `geodesic` between minima | the long option names of `nebmain` |
| `step3_settings` | step 3: every transition-state guess optimized at order 1; with `states`, the optimizations of the crossing points | the long option names of `optmain` |
| `step4_settings` | step 4: the IRC of every transition state, and the minimizations (the ends of an IRC, the inputs, the ends of the meta-IRC from a crossing point) | the long option names of `optmain`, and `step4b_opt_method` |
| `shared_settings` | the constraints and bias potentials of every step, merged into `step1_settings`, `step3_settings`, `step4_settings` and `ts_conformer_settings` | the long option names of the shared options |
| `ts_conformer_settings` | the conformer search of every transition state (`ts_conformers`): `confsearch -tsconf` | the long option names of `confsearch` |
| `top_n_candidates` | the transition-state guesses of a job that step 3 optimizes | a number |

**What a file must have (2.4.0).** A run that explores names its way of exploring:
`method` in `mapper_settings` (or `-map_opt method=NAME`); there is no default (up to 2.3.0 it
was `afir_ts`, and `addf` for plain variables). It has the blocks `step1_settings`,
`step3_settings` and `step4_settings`; an empty block `{}` takes the defaults, and a file
without one of them is refused with the name of the block. `step2_settings` may be left out:
then step 2 is skipped (the guesses are the maxima of the AFIR path itself, as with
`method_relax=off`, and the chains of `idpp` and `geodesic` are evaluated once along the
interpolation). A run with `-single_points` needs `step1_settings` alone and no method (it
explores nothing; a method of the file is set aside with a note, one on the command line is
refused); `-remap` runs its own method (`remap`); `-merge` needs no block. Without `-cfg` the
command reads `./config.json`; when that file does not exist the settings are empty and the
required blocks are missing. A settings file of MultiOptPy needs `"method": "afir_ts"` added,
and `"step2_settings": {}` where its paths should be relaxed as before.

**One surface.** The keys that set the surface (the table [The step blocks](#the-step-blocks),
`step1_settings`) are given once in `step1_settings`; steps 3 and 4 and `ts_conformer_settings`
take them where they do not set them. A run whose steps differ there is refused with the
differences: a network is explored on one surface, and drawn again on another by a run of its
own (`-remap RUN_DIR`).

## The command line and the file

The defaults come first, the settings file goes over them, `-map_opt` over `mapper_settings`
of the file, and an option of its own over both:

| Option | Key | How |
|---|---|---|
| `-map_opt KEY=VALUE ...` | a key of mopt-rs in `mapper_settings` (those not marked MultiOptPy below) and `method_KEY` | over `mapper_settings`; MultiOptPy's keys are refused here (they stand in the file or have their own options) |
| `--temperature` | `temperature_K` | over the file |
| `--rmsd_threshold` | `rmsd_threshold` | over the file |
| `--max_iter` | `max_iterations` | over the file |
| `--afir_gamma` | `afir_gamma_kJmol` | over the file |
| `--max_pairs` | `max_pairs` | over the file |
| `--dist_lower`, `--dist_upper` | `dist_lower_ang`, `dist_upper_ang` | over the file |
| `--output_dir` | `output_dir` | over the file |
| `--rng_seed` | `rng_seed` | over the file |
| `--active_atoms` | `active_atoms` | over the file (numbers from 1, with spaces or `,`) |
| `--exclude_nodes` | `excluded_node_ids` | over the file |
| `--negative_gamma` | `include_negative_gamma` | either turns it on |
| `--exclude_bond_rearrangement` | `exclude_bond_rearrangement` | either turns it on |
| `--use_rcmc` | `use_rcmc` | either turns it on |
| `--rcmc_temperature`, `--rcmc_time`, `--rcmc_start_node` | `kinetics_temperature`, `kinetics_time`, `kinetics_start` | the option over `kinetics_*` of the file, which goes over `rcmc_temperature_K`, `rcmc_reaction_time_s`, `rcmc_start_node_id` |
| `--max_workers` | `workers` | over `workers`, which goes over `n_parallel` |
| `-n` | `top_n_candidates` | over the file |
| `-smiles` | `smiles` | replaces the list of the file |
| `-osp` | `software_path_file` of `step1_settings`, `step3_settings`, `step4_settings` and `ts_conformer_settings` | replaces the value of the blocks |

The values of `-map_opt` are texts, read as the file's are: `"300"` is the number 300,
`on`, `true`, `yes` and `1` switch a setting on, `off`, `false`, `no`, `0` and `none` off. One
`-map_opt` takes several settings (`-map_opt method=afir_ts priority=tabu stop=nothing_new:20`);
the settings of `kinetics_*` that may be lists take `;` between the values
(`kinetics_temperature=300;500`).

**The shared options.** The hard constraints (`-fix`, `-pc`, `-gfix`, `-uc`, `-vc_fix`) and the
static bias potentials (`-ma`, `-kp`, `-ubias`, `-wwp`, ...: every key of the table
[`shared_settings`](#shared_settings)) are options shared by every step. An option on the command
line replaces the value of the same key in `shared_settings` (the log says so); the shared
values are merged into `step1_settings`, `step3_settings`, `step4_settings` and
`ts_conformer_settings`, where a key that a block sets itself wins (the log says so, and the
steps must still be on one surface). `step2_settings` may repeat a shared value and may not
change it. `-ma` of `run_mapper` is a static AFIR bias of the surface of every step under the
pushes of the jobs (MultiOptPy replaces it in every job); `manual_AFIR` of `step1_settings` is
replaced by the pushes of the jobs, with a note.

**A restart.** `run_mapper --restart RUN_DIR` reads the options of the run from
`RUN_DIR/settings.json` (the command line in effect, written when the run started; options
given with `--restart` go over them) and the settings file from `RUN_DIR/config_snapshot.json`
(the settings file as the run read it); `-cfg` is not read then. `--config FILE` (the options
of the command line as a file, the format of `settings.json`) cannot be given with
`--restart`, and `--dump-config FILE` writes the options in effect instead of running. See
[mapper.md](mapper.md#interruption-and-restart).

## Names and spellings

- **The name of the method** (`method`): letters in any case, and `-` stands for `_`
  (`DS-AFIR`, `se-gsm`). `afir` is `afir_ts`, `dsafir` is `ds_afir`, `segsm` is `se_gsm`.
  `se_gsm` and `gnt` are the method `afir_ts` with `method_step1=se_gsm` or `gnt`, and
  `ds_afir`, `gsm`, `fsm`, `ieip`, `idpp` and `geodesic` the method `pairs` with the name of the
  method between minima: their `method_KEY` settings are those of `afir_ts` and of `pairs` in
  [the table of the methods](#method_key-the-settings-of-the-methods). A name that starts with
  `python:` is taken as it is.
- **The names of the two-point methods** (`method_relax`, `method_step1`, `method_path`): any
  case, `-` for `_` (`DS-AFIR`).
- **Switches** (true or false): JSON `true` and `false`, or the words `true`, `on`, `yes`, `1`
  and `false`, `off`, `no`, `0`, `none`. **Numbers**: a JSON number or a text of one
  (`"1e-3"`). **Words** (`schedule`, `crossing_afir`, `path_peaks`, `queue_energy`, ...) in
  any case.
- **MultiOptPy's keys are read as they are**: the keys marked MultiOptPy in `mapper_settings`
  with their names and units (`temperature_K`, `afir_gamma_kJmol`, `n_parallel`, `rcmc_*`),
  `top_n_candidates`, and the step blocks with the long option names of `optmain`. MultiOptPy's
  defaults are kept but two: `rmsd_threshold` (0.125 instead of 0.30 Angstrom) and
  `energy_tolerance_kcalmol` (0.05 instead of 1 kcal/mol). The keys of a settings file of
  `run_autots` (`work_dir`, `step1_method`, `workflow`, ...) are reported in the log and not
  used.
- **The step blocks** take the long option names (`"opt_method"`). Their reader also takes a
  flag (`"opt"`, `"-opt"`), but the mapper looks up by its long name every key it treats
  itself (the surface given to steps 3 and 4, the shared options, `manual_AFIR`,
  `calc_exact_hess`, `opt_method`, `step4b_opt_method`), so give the long names.

## A minimal file

```json
{
  "mapper_settings": {"method": "afir_ts"},
  "step1_settings": {"othersoft": "gfn1xtb"},
  "step3_settings": {},
  "step4_settings": {}
}
```

The AFIR pushes of `afir_ts` with MultiOptPy's defaults (100 kJ/mol, the pairs between 1.5 and
5.0 Angstrom, 50 jobs), the built-in GFN1-xTB in every step, the guesses taken from the AFIR
paths without a relaxation (no `step2_settings`), and the defaults of steps 3 and 4.

## A full file

```json
{
  "mapper_settings": {
    "method": "afir_ts",
    "method_relax": "neb",
    "afir_gamma_kJmol": 150,
    "dist_lower_ang": 1.5,
    "dist_upper_ang": 5.0,
    "max_iterations": 100,
    "stop": "nothing_new:20",
    "temperature_K": 300,
    "pressure_Pa": 101325,
    "queue_energy": "electronic",
    "priority": "kinetics",
    "kinetics_time": 1e-3,
    "kinetics": "on",
    "rmsd_threshold": 0.125,
    "energy_tolerance_kcalmol": 0.05,
    "rng_seed": 7,
    "workers": 2,
    "schedule": "batch",
    "ts_conformers": true,
    "path_peaks": "failed",
    "html_report": true,
    "output_dir": "mapper_output"
  },
  "top_n_candidates": 3,
  "shared_settings": {"keep_pot": ["0.5", "1.5", "1,2"]},
  "step1_settings": {"othersoft": "gfn1xtb", "electronic_charge": 0, "spin_multiplicity": 1,
                     "NSTEP": 300},
  "step2_settings": {"NSTEP": 30},
  "step3_settings": {"opt_method": ["rsirfo_block_bofill"], "calc_exact_hess": 5, "NSTEP": 200},
  "step4_settings": {"intrinsic_reaction_coordinates": ["0.1", "300", "lqa"],
                     "step4b_opt_method": ["rsirfo_block_fsb"], "NSTEP": 400},
  "ts_conformer_settings": {"confsearch_options": ["method=afir"]}
}
```

The pushes at 150 kJ/mol, their paths relaxed by the chain of `nebmain` (30 iterations), the
next minimum chosen by its population after 1 ms (`priority=kinetics`), the kinetics of the
network when the exploration ends, two jobs at the same time, a conformer search of every
transition state, and at most 100 jobs, or fewer when 20 jobs in a row find no new minimum.
`keep_pot` of `shared_settings` holds the distance of atoms 1 and 2 near 1.5 Angstrom in every
step (a bias of the surface of the run; the dissociation channels are then off, with a note).

**Hard constraints and their method.** A distance held at 1.5 Angstrom in every step, and
every optimization, IRC and vibrational analysis taking its steps and modes within the null
space of the constraints (2.5.0, the default; [optimization](optimization.md), "How the hard
constraints are kept"):

```json
{
  "mapper_settings": {"method": "afir_ts"},
  "shared_settings": {"projection_constrain": ["manual", "bond", "1,2", "1.5"],
                      "constraint_method": "nullspace"},
  "step1_settings": {"othersoft": "gfn1xtb"},
  "step3_settings": {},
  "step4_settings": {}
}
```

`projection_constrain` takes the words of `-pc` as a list of strings, a group after another
(`["bond", "1,2", "oop", "3,1,4,5"]`; with `manual`, every group has its value:
`["manual", "bond", "1,2", "1.5", "manual", "oop", "3,1,4,5", "20"]`). `constraint_method` is
`nullspace` (the default from 2.5.0) or `projection`; a step that sets it in its own block wins.

## Every key

The columns: the block, the key, its type (a text is a JSON string, a number a JSON number or a
text of one, true or false as in [Names and spellings](#names-and-spellings), a list a JSON
array), the default, what it does, the values it takes, where it acts, and whether a file must
have it (2.4.0). A key that a table does not list is refused, but the keys of the step blocks
and of `ts_conformer_settings`, which are the options of their commands.

### Top level

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| (top level) | `mapper_settings` | object | empty | the settings of the mapper ([below](#mapper_settings)) | the keys of `mapper_settings` | the run | `method` in it, for a run that explores |
| (top level) | `step1_settings` | object | none | the AFIR optimizations and the surface of the run | the options of `optmain` | step 1, every step | yes (but with `-merge`) |
| (top level) | `step2_settings` | object | none (step 2 skipped) | the chain relaxation of the paths | the options of `nebmain` | step 2 | no |
| (top level) | `step3_settings` | object | none | the optimizations of the transition states and crossing points | the options of `optmain` | step 3 | yes (but with `-single_points`, `-merge`) |
| (top level) | `step4_settings` | object | none | the IRC and the minimizations | the options of `optmain`, `step4b_opt_method` | step 4 | yes (but with `-single_points`, `-merge`) |
| (top level) | `shared_settings` | object | empty | the constraints and bias potentials of every step | the keys of [`shared_settings`](#shared_settings) | every step | no |
| (top level) | `ts_conformer_settings` | object | empty | the conformer searches of the transition states | the options of `confsearch` | `ts_conformers` (a note when it is off) | no |
| (top level) | `top_n_candidates` | number | 3 | the transition-state guesses of a job that are optimized, the highest first (MultiOptPy; `-n` goes over it) | 1 or more (0 counts as 1) | step 3 | no |
| (top level) | `initial_mol_file` | any | | a key of `run_autots` (MultiOptPy): reported and not used | | | no |
| (top level) | `work_dir` | any | | a key of `run_autots`: reported and not used | | | no |
| (top level) | `software_path_file_source` | any | | a key of `run_autots` (MultiOptPy): reported and not used | | | no |
| (top level) | `run_step4` | any | | a key of `run_autots`: reported and not used | | | no |
| (top level) | `skip_step1` | any | | a key of `run_autots`: reported and not used | | | no |
| (top level) | `skip_to_step4` | any | | a key of `run_autots`: reported and not used | | | no |
| (top level) | `check_frequencies` | any | | a key of `run_autots`: reported and not used | | | no |
| (top level) | `html_report` | any | | a key of `run_autots`: reported and not used (the report of the mapper is `html_report` of `mapper_settings`) | | | no |
| (top level) | `afir_symmetry_break` | any | | a key of `run_autots`: reported and not used (that of the mapper is `afir_symmetry_break` of `mapper_settings`) | | | no |
| (top level) | `step1_method` | any | | a key of `run_autots`: reported and not used (the method of the mapper is `method` of `mapper_settings`) | | | no |
| (top level) | `step2_method` | any | | a key of `run_autots`: reported and not used | | | no |
| (top level) | `workflow` | any | | a key of `run_autots`: reported and not used | | | no |

### `mapper_settings`

Every key of mopt-rs (those not marked MultiOptPy) may also be given with `-map_opt KEY=VALUE`.

#### The way of exploring and the end of the run

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `mapper_settings` | `method` | text | none | the way a job explores a minimum ([mapper.md](mapper.md#what-a-job-does)) | from one minimum: `afir_ts`, `se_gsm`, `gnt`, `addf`, `nanoreactor`, `upward`; between minima (two or more inputs): `ds_afir`, `gsm`, `fsm`, `ieip`, `idpp`, `geodesic`; towards a goal: `connect`; `python:MODULE:CLASS`; a registered name | every job | yes, for a run that explores |
| `mapper_settings` | `method_KEY` | text or number | the method's | a setting of the method, `method_` and its key ([the table of the methods](#method_key-the-settings-of-the-methods)); a key the method does not have is refused before the run starts | the keys of the method | the method | no |
| `mapper_settings` | `priority` | text | `boltzmann`; `rrt` with `goal` (but with `method=connect`); `kinetics` with `use_rcmc` | the choice of the next minimum | `boltzmann`, `tabu`, `water_filling`, `water_filling_adaptive`, `boltzmann_heated`, `tabu_heated`, `kinetics`, `rrt`, `pareto`, `python:MODULE:CLASS`, a registered name | the queue | no |
| `mapper_settings` | `priority_KEY` | text or number | the rule's | a setting of `priority=pareto` (`priority_objectives`: `energy`, `visits`, `untried`, `links`, `,` between them; the first three by default) or of a rule of one's own ([mapper.md](mapper.md#a-rule-of-ones-own-for-the-next-minimum-prioritypythonmoduleclass)) | the keys of the rule | the queue; refused with another priority | no |
| `mapper_settings` | `queue_energy` | text | `electronic` | the energies of the search: `electronic`, the queue (`boltzmann`, `tabu`, ...) ranks the minima by their electronic energies and `priority=kinetics` takes Eyring's rates of them unless `kinetics_rate_theory` names a theory (as up to 2.3.0); `free`, their free energies where their vibrations are known and the electronic energies of the others, and `priority=kinetics` with the rate theory `auto`. The kinetics at the end and the report take the free energies either way | `electronic`, `free` | the queue, `priority=kinetics` | no |
| `mapper_settings` | `max_iterations` | whole number | 50 | (MultiOptPy) the jobs of the run; 0: no limit; with `-remap` and no limit given, every item of the first network (`--max_iter` goes over it) | 0 or more | the run | no |
| `mapper_settings` | `stop` | text | none | further stop rules, `;` between them | `nothing_new:N` (no new minimum in N jobs in a row), `rank_unchanged:R,N`, `max_jobs:N`, a registered rule | the run | no |
| `mapper_settings` | `rng_seed` | whole number | 42 | (MultiOptPy) the seed of the order of the pairs and of every random choice (the structures of SMILES, the dynamics of `nanoreactor`, the conformer searches of `ts_conformers`; `--rng_seed` goes over it) | 0 or more | the run | no |
| `mapper_settings` | `excluded_node_ids` | list of whole numbers | none | (MultiOptPy) minima that are kept but never explored (`--exclude_nodes` goes over it) | node numbers | the queue | no |
| `mapper_settings` | `exclude_bond_rearrangement` | true or false | false | (MultiOptPy) new minima whose bond graph is not that of their input are not explored (`--exclude_bond_rearrangement` turns it on too) | | the queue | no |
| `mapper_settings` | `max_bond_changes` | whole number or text | no limit | new minima whose bonds changed more than this many times on the way from their input are not explored; 0: the conformers of the inputs only | 0 or more; `inf`, `infinity`, `none`, `off`: no limit | the queue | no |
| `mapper_settings` | `max_species_changes` | whole number or text | no limit | the same for the chemical species (the SMILES string) | 0 or more; `inf`, `infinity`, `none`, `off` | the queue | no |
| `mapper_settings` | `goal` | text | none | the goal structure (a file: the first frame of an xyz file, or a variables file), optimized like the inputs and never explored ([mapper.md](mapper.md#towards-a-goal-priorityrrt-and-methodconnect)) | a path | `priority=rrt`, `method=connect` (which need it) | no |
| `mapper_settings` | `goal_stop` | true or false | true | the exploration ends when the goal is joined to a start | | the run | no |
| `mapper_settings` | `goal_match` | text | `structure` | what counts as the goal | `structure` (the goal structure itself), `bonds` (a minimum with the bond graph of the goal) | the run | no |
| `mapper_settings` | `accept_temperature` | number | 7500 with `priority=rrt`, off otherwise | the temperature (K) of the acceptance filter of new minima: a new minimum is explored with the probability min(1, exp(-(E_PT - E_X) / kT)) | above 0 | new minima | no |
| `mapper_settings` | `rrt_goal_weight` | number | 1 | `c`, the weight of the similarity to the goal in the choices of `priority=rrt` | 0 or more | `priority=rrt` (refused with another) | no |
| `mapper_settings` | `rrt_locality` | number | 20 | `theta` of that similarity (per Angstrom) | above 0 | `priority=rrt` (refused with another) | no |

#### The pushes of `afir_ts`

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `mapper_settings` | `afir_gamma_kJmol` | number | 100 | (MultiOptPy) the collision energy of the pushes (kJ/mol; `--afir_gamma` goes over it) | above 0 | `afir_ts`, the paths towards crossing points | no |
| `mapper_settings` | `max_pairs` | whole number | 9999 | (MultiOptPy) the pairs of a minimum, the first of an order drawn with the seed and the number of the minimum (`--max_pairs` goes over it) | 1 or more | `afir_ts` | no |
| `mapper_settings` | `dist_lower_ang` | number | 1.5 | (MultiOptPy) the smallest distance of a pair (Angstrom; `--dist_lower`) | 0 or more, below `dist_upper_ang` | `afir_ts` | no |
| `mapper_settings` | `dist_upper_ang` | number | 5.0 | (MultiOptPy) the largest distance of a pair (Angstrom; `--dist_upper`) | above `dist_lower_ang` | `afir_ts` | no |
| `mapper_settings` | `active_atoms` | list of whole numbers | all atoms | (MultiOptPy) the atoms of the pairs, from 1 (`--active_atoms` goes over it) | atom numbers | `afir_ts` | no |
| `mapper_settings` | `include_negative_gamma` | true or false | false | (MultiOptPy) every pair is also pulled apart (`--negative_gamma` turns it on too) | | `afir_ts` | no |
| `mapper_settings` | `pair_bond_scale` | number | 1.2 | pairs closer than this times the sum of their covalent radii are bonded and not pushed; 0: every pair in the window | 0 or more | `afir_ts` | no |
| `mapper_settings` | `afir_fragments` | text | `atoms` | what the pushes act on | `atoms` (pairs of atoms, MultiOptPy's mapper), `molecules` (pairs of molecules as fragments) | `afir_ts` | no |
| `mapper_settings` | `cell_pushes` | true or false | false | on a variable cell, the cell itself is pushed too: every periodic lattice vector and every distance between the tips of two, compressed and stretched | | `afir_ts` with `variable_cell` | no |
| `mapper_settings` | `afir_symmetry_break` | text or number | `off` | with `on`, the start of a push from a minimum with a point group (within 1e-2 Bohr) is displaced by 0.01 Angstrom (RMS per atom, in a direction of the seed of the run and the job, without rigid motions; only the active atoms), so that a push along a symmetric direction can leave the symmetry; starts without symmetry, cells, and runs with constraints are taken as they are (2.4.0; off by default, as it found fewer minima on the LJ7 cluster of the quickstart; see mapper.md) | `on`, `off`, a displacement in Angstrom (above 0, at most 0.1) | `afir_ts` (the pushes of pairs and the extended pushes) | no |
| `mapper_settings` | `extended_pushes` | text | `off` | experimental: further tasks that push other coordinates than distances | `off`; `on` (dihedral and oop); `dihedral`, `oop`, `angle` with `,` between them | `afir_ts` | no |
| `mapper_settings` | `extended_gamma_kJmol` | number | the gamma of the pairs | the barrier (kJ/mol) that the force of an extended push removes | above 0 | `extended_pushes` | no |
| `mapper_settings` | `extended_multiplicity` | number | 3 | the multiplicity of the torsions | 1 or more | `extended_pushes` | no |
| `mapper_settings` | `extended_oop_min_deg` | number | 10 | the smallest out-of-plane angle (degrees) of a centre that is pushed through its plane | 0 to 90 | `extended_pushes` | no |
| `mapper_settings` | `extended_angle_max_deg` | number | 170 | the largest angle (degrees) of a triple that is opened | 0 to 180 | `extended_pushes` | no |

#### When two structures are the same

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `mapper_settings` | `rmsd_threshold` | number | 0.125 | (MultiOptPy) the largest RMSD (Angstrom) after the best matching of equivalent atoms of two structures that are one node; MultiOptPy's default is 0.30 (`--rmsd_threshold` goes over it) | above 0 | the nodes | no |
| `mapper_settings` | `energy_tolerance_kcalmol` | number | 0.05 | (MultiOptPy) the largest difference of their energies (kcal/mol); MultiOptPy's default is 1.0 | above 0 | the nodes | no |
| `mapper_settings` | `mirror` | true or false | false | whether a mirror image is the same minimum (and the mirror image of a fragment the same fragment) | | the nodes | no |
| `mapper_settings` | `variable_tolerance` | number | 0.01 | points of plain variables closer than this (in the units of the variables) are the same | above 0 | plain variables | no |
| `mapper_settings` | `identity_scope` | text | `high` | which atoms of an ONIOM network decide whether two structures are one node | `high` (the core), `active_site:R` (the core and the atoms of the environment within R Angstrom of it in the first input); `all` is refused | ONIOM | no |

#### Inputs

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `mapper_settings` | `smiles` | text or list of texts | none | input structures given as SMILES, each built in 3D and relaxed with UFF, after the input files (`-smiles` replaces it) | SMILES | the inputs | no |
| `mapper_settings` | `entrance_structures` | whole number | 0 | structures of the entrance channel of the first input (its molecules turned and placed in contact at random) as further inputs | 0 or more; refused with constraints, bias potentials, several states, plain variables, `-remap`, `-single_points`, `-merge` | the inputs | no |
| `mapper_settings` | `entrance_contact` | number | 1.0 | how close those molecules are placed: times the sum of the van der Waals radii of their nearest atoms | a number | `entrance_structures` | no |

#### Jobs at the same time and their files

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `mapper_settings` | `workers` | whole number | 1 | jobs at the same time (`--max_workers` goes over it, it over `n_parallel`) | 1 or more | the jobs | no |
| `mapper_settings` | `n_parallel` | whole number | 1 | (MultiOptPy) the jobs at the same time, under `workers` | 1 or more | the jobs | no |
| `mapper_settings` | `batch_size` | whole number | `workers` | the jobs chosen together in the schedule `batch` | 1 or more | the jobs | no |
| `mapper_settings` | `schedule` | text | `batch` | `batch`: the jobs of a batch are kept in the order of their numbers when all have ended; `rolling`: a job starts when a worker is free and is kept when it ends ([mapper.md](mapper.md#several-jobs-at-the-same-time)) | `batch`, `rolling` | the jobs | no |
| `mapper_settings` | `worker_timeout_s` | number | no limit | (MultiOptPy) a job that runs longer (seconds) is stopped and recorded as failed | above 0 | the jobs | no |
| `mapper_settings` | `save_job_steps` | true or false | true | the trajectories of the stages, the logs and live pages of the jobs, and the bands of every NEB iteration are saved; false: the network, the decisions, the checkpoint and the paths without them | | the files | no |
| `mapper_settings` | `job_files` | text | `remove` | the directory of a job (`jobs/job_NNNNNN/`: trajectories, bands, files of the searches) when its results are in the network. `remove`: it goes; its page (`jobs/job_NNNNNN.html`), its log and the imaginary modes (`structures/TS*_mode.molden`) stay; `keep_failed`: only the directories of failed jobs stay; `keep`: every one | `remove`, `keep_failed`, `keep` | the files | no |
| `mapper_settings` | `journal` | text | `remove` | the journal of the evaluations of a job (`jobs/job_NNNNNN/evaluations.journal`) is removed when the job is kept in the network file, or stays | `remove`, `keep` | the files | no |

#### Minima, IRC, and saddle points of higher order

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `mapper_settings` | `verify_minima` | true or false | true | every minimization (the inputs, the ends of an IRC, quenched frames) checks the Hessian and keeps the wavenumbers; false: converged structures are taken unchecked | | step 4 | no |
| `mapper_settings` | `irc_hessians` | true or false | true | the IRC computes the exact Hessian at every `irc_hessian_interval`-th point, unless `calc_exact_hess` of `step4_settings` is given | | step 4 (IRC) | no |
| `mapper_settings` | `irc_hessian_interval` | whole number | 10 | the points between those exact Hessians | 1 or more | step 4 (IRC) | no |
| `mapper_settings` | `irc_end_threshold_cm1` | number | 50 | the smallest imaginary wavenumber (cm^-1) of an optimized end of an IRC that starts a search for a TS–TS link; a single weaker one gives a minimum with a warning | 0 or more | step 4 | no |
| `mapper_settings` | `bifurcation_threshold_cm1` | number | 50 | how negative the curvature across the path at an exact Hessian of an IRC must be (cm^-1) to record a possible bifurcation | above 0 | step 4 (IRC) | no |
| `mapper_settings` | `confirm_bifurcations` | true or false | false | a possible bifurcation is tried both ways across the path and minimized | | step 4 (IRC) | no |
| `mapper_settings` | `higher_saddles` | true or false | false; true with `method=upward` or `upward` | saddle points of order 2 or more are optimized at their order and descended from (experimental) | | the jobs | no |
| `mapper_settings` | `max_saddle_order` | whole number | 2 | the highest order followed | 2 to 9; only with `higher_saddles` | `higher_saddles` | no |
| `mapper_settings` | `upward` | true or false | false | upward searches by high-index saddle dynamics from the transition states of every minimum (experimental; turns `higher_saddles` on) | | the jobs | no |
| `mapper_settings` | `upward_modes` | whole number | 2 | the softest stable modes of a transition state pushed along | 1 or more (0: the default) | `upward` | no |
| `mapper_settings` | `ts_conformers` | true or false | false | the conformers of every transition state are searched with its saddle direction held (`confsearch -tsconf` with `ts_conformer_settings`) | refused with several states, plain variables, `-remap`, `-single_points` | step 3 | no |
| `mapper_settings` | `path_peaks` | text or true or false | `failed` | which highest points of the paths are saved beside the network | `failed` (also `on`, `true`): of a path that gave no transition state; `all`; `off` (also `false`) | the files | no |
| `mapper_settings` | `ts_searches` | text | `all` | for which paths transition states are searched ([mapper.md](mapper.md#fewer-searches-of-transition-states-ts_searches)); the maxima that are left out stand for them as path peaks | `all`; `none`: the run explores by its paths alone; `unless_fast`: not for steps shown to be fast | steps 3 and 4 | no |
| `mapper_settings` | `fast_rate` | number | 1e6 | the rate constant (1/s, at `temperature_K`) from which a step is fast enough in both directions | above 0; only with `ts_searches=unless_fast` | `ts_searches` | no |
| `mapper_settings` | `fast_margin_kJmol` | number | 10 | how far (kJ/mol) the barriers of the path must lie below the barrier of `fast_rate` | 0 or more; only with `ts_searches=unless_fast` | `ts_searches` | no |
| `mapper_settings` | `channels` | true or false | true | dissociation channels: an end of an IRC whose molecules are apart is a channel, its fragments optimized on their own once; false: every end is minimized | off, with a note, when the run has constraints or bias potentials (refused when given on) | step 4 | no |
| `mapper_settings` | `channel_margin` | number | 1.0 | Angstrom over the sums of the van der Waals radii within which two molecules are in contact | 0 or more | `channels` | no |
| `mapper_settings` | `confirm_dissociations` | true or false | false | a relaxed scan from every complex of two molecules towards its dissociation channel | | the jobs | no |
| `mapper_settings` | `dissociation_scan_step` | number | 0.3 | the step of that scan (Angstrom) | above 0; only with `confirm_dissociations` | `confirm_dissociations` | no |
| `mapper_settings` | `dissociation_scan_tolerance` | number | 0.5 | a maximum of the scan more than this (kcal/mol) above the channel is a barrier | 0 or more; only with `confirm_dissociations` | `confirm_dissociations` | no |
| `mapper_settings` | `refine` | text | `off` | no setting of a run: a value that asks for it is refused, and a network is drawn again on another surface by `run_mapper -remap RUN_DIR` | `off`, `false`, `no`, `none` | | no |

#### Thermochemistry and kinetics

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `mapper_settings` | `temperature_K` | number | 300 | (MultiOptPy) the temperature (K) of the Boltzmann priority and of the free energies of the nodes (`--temperature` goes over it) | above 0 | the queue, the nodes, the kinetics | no |
| `mapper_settings` | `pressure_Pa` | number | 101325 | the pressure (Pa) of the standard state of the free energies and of the kinetics | above 0 | the nodes, the kinetics | no |
| `mapper_settings` | `concentration_molL` | number | none (the gas) | the concentration (mol/L) of the standard state of a solution, in place of the gas at `pressure_Pa` | above 0 | the nodes, the kinetics | no |
| `mapper_settings` | `kinetics` | true or false | false | the kinetics of the network when the exploration ends, with the `kinetics_*` settings ([mapper.md](mapper.md#the-kinetics-at-the-end-of-a-run)) | | the end of the run | no |
| `mapper_settings` | `use_rcmc` | true or false | false | (MultiOptPy) selects `priority=kinetics` with the solver `rcmc` unless `kinetics_solver` names another (`--use_rcmc` turns it on too) | refused with another `priority` | the queue | no |
| `mapper_settings` | `rcmc_temperature_K` | number or list | the temperature of the run | (MultiOptPy) `kinetics_temperature` of `priority=kinetics`, under it (`--rcmc_temperature` goes over both); not used by other priorities | above 0 | `priority=kinetics` | no |
| `mapper_settings` | `rcmc_reaction_time_s` | number or list | 1 | (MultiOptPy) `kinetics_time`, under it (`--rcmc_time`) | above 0 | `priority=kinetics` | no |
| `mapper_settings` | `rcmc_start_node_id` | whole number | the node of the first input | (MultiOptPy) `kinetics_start`, under it (`--rcmc_start_node`) | a node number | `priority=kinetics` | no |
| `mapper_settings` | `kinetics_score` | text or list | `population` | the score of a minimum | `population`, `max_population`, `residence`, `discovery_flux` | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_solver` | text | `propagate`; `rcmc` with `use_rcmc` | the solver of the populations ([kinetics.md](kinetics.md)) | `propagate`, `rcmc`, `legacy_rcmc` (MultiOptPy's numbers; refused with `egme` and `two_grain`), `expm`, the other solvers of `run_kinetics` | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_time` | number or list | 1 | the time of interest (s); the kinetics at the end writes the 13 decades up to it | above 0 | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_temperature` | number or list | `temperature_K` | the temperature of the kinetics (K) | above 0 | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_start` | whole number or text | the node of the first input | the node that holds all population at the start | a node number, or `EQ` and its number | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_energy` | text | `electronic` | the energies of the stationary points of `eyring` | `electronic`, `free` | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_clamp` | text | `consistent` | a saddle point below one of its minima | `consistent`, `legacy`, `none` | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_time_rule` | text | `gershgorin` | the rule of the solver for which states have relaxed at a time | `gershgorin`, `eigen`, `diag` | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_tolerance` | number | 1e-8 | the tolerance of `propagate` | above 0 | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_rate_theory` | text or list | `auto` (the kinetics at the end; `priority=kinetics` with `queue_energy=free`), `eyring` (`priority=kinetics` with `queue_energy=electronic`) | the rate constants: `auto`, free energies from the wavenumbers the nodes keep and the electronic energy of a node without them (2.4.0); `eyring`, of one energy per node (the electronic one unless `kinetics_energy=free`; up to 2.3.0 the default of both) | `auto`, `eyring`, `tst`, `rrkm` | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_corrections` | text | none | corrections of the rate constants, `,` between them | `wigner`, `bell`, `eckart`, `skodje_truhlar`, `kappa`, `landau_zener`, `zhu_nakamura`, `none` | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_kappa` | number | none | a transmission coefficient (adds `kappa` to the corrections) | a number | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_pressure` | number | `pressure_Pa` | the pressure of the standard state of the kinetics (Pa) | above 0 | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_concentration` | number | `concentration_molL` | the concentration of the standard state of the kinetics (mol/L) | above 0 | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_model` | text | `canonical` | the kinetic model: thermal minima (`canonical`), the energy-grained master equation (`egme`), a hot grain of the intermediates (`two_grain`) | `canonical`, `egme`, `two_grain` | `priority=kinetics`, `kinetics` | no |
| `mapper_settings` | `kinetics_egme_grain` | number | 50 | the width of a grain (cm^-1) | a number | `kinetics_model=egme` | no |
| `mapper_settings` | `kinetics_egme_above` | number | 40 | how far the grains reach above the highest saddle point (in k_B T) | a number | `kinetics_model=egme` | no |
| `mapper_settings` | `kinetics_collision_model` | text | `exponential_down` | the collisions with the bath gas | `exponential_down` (with `kinetics_energy_transfer`), `strong` | `kinetics_model=egme` | no |
| `mapper_settings` | `kinetics_energy_transfer` | number | none | the mean energy transferred downwards in a collision (cm^-1; 200 for N2) | a number; needed by `exponential_down` | `kinetics_model=egme` | no |
| `mapper_settings` | `kinetics_collision_frequency` | number | none | the frequency of the collisions (1/s), or from `kinetics_bath` | a number | `kinetics_model=egme` | no |
| `mapper_settings` | `kinetics_bath` | text | none | the bath gas `SIGMA:EPS:MASS` (Angstrom, K, amu; `3.62:97.5:28.0` for N2), for Lennard-Jones collisions at the pressure of the run | `SIGMA:EPS:MASS` | `kinetics_model=egme` | no |
| `mapper_settings` | `kinetics_lennard_jones` | text | none | the Lennard-Jones constants of the molecules `SIGMA:EPS` (Angstrom, K) | `SIGMA:EPS`, both above 0 | `kinetics_model=egme` | no |
| `mapper_settings` | `kinetics_cooling_rate` | number | none | the rate (1/s) at which a hot grain cools | a number | `kinetics_model=two_grain` | no |
| `mapper_settings` | `kinetics_hot_threshold` | number | 0.1 | the diagnostic above which an intermediate gets a hot grain | a number | `kinetics_model=two_grain` | no |

The `kinetics_*` settings are refused unless `priority=kinetics` or `kinetics` is on, and the
settings of a model that is not chosen are refused. `kinetics_temperature`, `kinetics_time`,
`kinetics_rate_theory` and `kinetics_score` (and `rcmc_temperature_K`,
`rcmc_reaction_time_s`) may be lists of the same length, taken in turn by the jobs; the
kinetics at the end takes their first values ([mapper.md](mapper.md#settings)).

#### Several electronic states and crossing points

Every key of this table but `states` and `crossings` needs `states`; `crossing_pushes` and
`crossing_from` also need `crossings` on ([mapper.md](mapper.md#several-electronic-states-transition-states-and-crossing-points-together)).

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `mapper_settings` | `states` | text | one state, that of the inputs | the electronic states of the run, PES1, PES2, ...: `CHARGE,MULTIPLICITY[,ROOT]` with `;` between them (`0,1;0,3`) | two or more different states; `off`, `none`: one state | every stage | no |
| `mapper_settings` | `crossings` | true or false | true with `states` | the crossing points between the states are searched from every minimum | true needs `states` | the jobs | no |
| `mapper_settings` | `crossing_pairs` | text | `all` | which pairs of states | `all`, `adjacent` (PESk with PESk-1 and PESk+1) | the jobs | no |
| `mapper_settings` | `crossing_afir` | text | `gp` | the AFIR paths towards crossing points for every push of `afir_ts` | `gp` (also `on`, `true`, `yes`), `model`, `both`, `off` (also `false`, `no`, `none`; needs `crossing_direct`) | the jobs | no |
| `mapper_settings` | `crossing_direct` | true or false | false | the crossing point is also optimized from every minimum itself | | the jobs | no |
| `mapper_settings` | `crossing_pushes` | text | the pairs of atoms of `afir_ts` | the pushes of those paths by their fragments: `GAMMA:ATOMS:ATOMS` with `;` between them (kJ/mol; atoms from 1 with `,` and `-`) | `150:1,4:7-8` | the jobs | no |
| `mapper_settings` | `crossing_from` | text | `all` | the minima that have crossing tasks | `all`, `inputs` | the jobs | no |
| `mapper_settings` | `ts_states` | text | all | the states on which transition states are searched | PES numbers with `,` between them, or `none` | the jobs | no |
| `mapper_settings` | `crossing_smf_alpha` | number | 0.011426 (30 kJ/mol) | `alpha` of the seam model function (Hartree) | above 0 | `crossing_afir=model`, the candidates of `gp` | no |
| `mapper_settings` | `crossing_amf_alpha` | number | 0.011426 (30 kJ/mol) | `alpha` of the Avoiding model function (Hartree) | above 0 | `crossing_afir=model` | no |
| `mapper_settings` | `crossing_amf_branch` | text | `upper` | the adiabatic state of the Avoiding model function | `upper`, `lower` | `crossing_afir=model` | no |
| `mapper_settings` | `crossing_step` | number | 0.1 | the largest step of the paths towards crossing points and of their optimization (Angstrom) | above 0 | crossing searches | no |
| `mapper_settings` | `crossing_gap` | number | 0.001 | the largest gap of the two states at a crossing point (Hartree) | above 0 | crossing searches | no |
| `mapper_settings` | `crossing_candidate_prominence` | number | 0.00019 (0.5 kJ/mol) | how far the function along a path must rise on both sides of a minimum for it to be a candidate (Hartree; 0: every minimum) | 0 or more | crossing searches | no |
| `mapper_settings` | `crossing_candidate_distance` | number | 0.05 | the smallest root-mean-square displacement between two candidates of a path, and between a candidate and a crossing point the job has found (Angstrom; 0: none) | 0 or more | crossing searches | no |
| `mapper_settings` | `crossing_parallel_stop` | true or false | false | a crossing search is ended where its two states run parallel | | crossing searches | no |
| `mapper_settings` | `crossing_parallel_gradient` | number | 0.01 | the difference of the two gradients below which the states count as parallel (Hartree/Bohr) | above 0 | `crossing_parallel_stop` | no |
| `mapper_settings` | `crossing_parallel_steps` | whole number | 10 | the iterations in a row that end such a search | 1 or more | `crossing_parallel_stop` | no |
| `mapper_settings` | `crossing_null_space` | true or false | true | a crossing search steps within the seam, in the null space of the branching plane, and closes the gap by a Newton step; false: down the projected gradient in all coordinates | | crossing searches | no |
| `mapper_settings` | `crossing_seam_check` | true or false | true | every accepted crossing point is analysed within the seam with the Hessians of both states | | crossing searches | no |
| `mapper_settings` | `crossing_mode_kill` | true or false | as `mode_kill` of `step3_settings` (false) | from a crossing point that is a saddle point on the seam (`SSP`, `2SSP`, ...) the search goes on, displaced along its imaginary modes within the seam; the saddle point is kept | needs `crossing_seam_check` | crossing searches | no |
| `mapper_settings` | `crossing_free_energy` | true or false | true | every crossing point the check analysed keeps its vibrations within the seam and gets the free energy of them (2.4.1; that of a conical intersection is an estimate) | | the free energies, the kinetics, the report | no |
| `mapper_settings` | `crossing_descend` | true or false | true | the meta-IRC on each of the two states from every crossing point and the minimization of its end | | step 4 | no |

#### The report, the files, and the stores

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `mapper_settings` | `output_dir` | text | `mapper_output` | (MultiOptPy) the run directory (`--output_dir` goes over it) | a path | the files | no |
| `mapper_settings` | `html_report` | true or false | true | `mapper_report.html` | | the files | no |
| `mapper_settings` | `store` | text | none | further stores of the network, `,` between them, besides the files of the run directory | `sqlite` (`reaction_network.sqlite`), `files`, a registered store | the files | no |

### `method_KEY`: the settings of the methods

`method_KEY` in `mapper_settings` (or `-map_opt`) is the setting `KEY` of the method of the run;
the keys of a method other than the method of the run are refused when the run starts. The
names of the run resolve to these methods: `se_gsm` and `gnt` to `afir_ts` (with `method_step1`),
`ds_afir`, `gsm`, `fsm`, `ieip`, `idpp` and `geodesic` to `pairs`; `remap` is the method of
`-remap`. A method `python:MODULE:CLASS` takes its settings itself. `KEY` in a key stands for
any key of the named two-point method ([reaction_paths.md](reaction_paths.md#the-registry-of-two-point-methods)).

| Method | Key | Type | Default | Meaning | Allowed values |
|---|---|---|---|---|---|
| `afir_ts` | `relax` | text | `neb` with `step2_settings`, `off` without | the chain method that relaxes the AFIR path before the guesses are taken; `off`: the maxima of the AFIR path itself | `neb`, `dmf`, `off` (also `none`, `false`, `no`, `0`) |
| `afir_ts` | `relax_KEY` | text or number | that method's | a setting of that method (`iterations`, `images`, `path`, `options`, `settings`), over `step2_settings`; without `step2_settings` it needs `method_relax` | the keys of `neb`, `dmf` |
| `afir_ts` | `step1` | text | `afir` | the method of the first path of a pair of atoms: the AFIR push, or a method that goes on from the minimum along the pair (`method=se_gsm` and `method=gnt` set it) | `afir`, `se_gsm`, `gnt` |
| `afir_ts` | `step1_KEY` | text or number | that method's | a setting of that method (not `driving` of `se_gsm` or `bonds` of `gnt`: the pair is what it goes along) | the keys of `se_gsm`, `gnt` |
| `addf` | `dissociation` | number | 2.0 | the bond scale of the test that ends a path as a dissociation channel (times the sums of the covalent radii) | 1 or more |
| `addf` | `dissociation_atoms` | text | all atoms | the atoms that test looks at (from 1, `,` and `-`) | atom numbers |
| `addf` | `initial` | number | 0.03 | the displacement along the stiffest mode on the first sphere (Angstrom) | a number |
| `addf` | `step` | number | 0.1 | the growth of the radius per sphere (Angstrom) | a number |
| `addf` | `spheres` | whole number | 300 | the spheres at most | a whole number |
| `addf` | `paths` | whole number | 5 | the largest distortions followed (0: all) | a whole number |
| `addf` | `angle` | number | 0.01 | the angle within which two distortions are one (rad) | a number |
| `addf` | `gradient` | number | 1e-3 | the largest gradient component of the minimum | a number |
| `addf` | `sphere_iterations` | whole number | 30 | the evaluations of a minimization on a sphere | a whole number |
| `addf` | `sphere_gradient` | number | 1e-4 | the RMS gradient within the sphere that ends it | a number |
| `nanoreactor` | `runs` | whole number | 2 | trajectories per minimum | 1 or more |
| `nanoreactor` | `steps` | whole number | 4000 | steps of a trajectory | 1 or more |
| `nanoreactor` | `time_step` | number | 0.5 | the time step (fs) | above 0 |
| `nanoreactor` | `temperature` | number | 2000 | the temperature of the thermostat (K) | above 0 |
| `nanoreactor` | `frame_every` | whole number | 10 | every how many steps a frame is kept | 1 or more |
| `nanoreactor` | `r1` | number | 2 Angstrom outside the farthest atom | the radius of the wide sphere (Angstrom) | above 0 |
| `nanoreactor` | `r2` | number | 0.45 of the distance of the farthest atom | the radius of the narrow sphere (Angstrom) | above 0 |
| `nanoreactor` | `k1` | number | 1.0 | the force constant of the wide sphere (kcal/mol/Angstrom^2 per amu) | above 0 |
| `nanoreactor` | `k2` | number | 5 | the force constant of the narrow sphere | above 0 |
| `nanoreactor` | `period` | number | 250 | the period of the walls (fs) | above 0 |
| `nanoreactor` | `wide` | number | 0.75 | the share of the period of the wide sphere | between 0 and 1 |
| `nanoreactor` | `detect` | text | `auto` | how a reaction is told | `auto`, `bonds`, `quench` |
| `nanoreactor` | `persist` | whole number | 3 | frames in a row with other bonds | 1 or more |
| `nanoreactor` | `quench_every` | whole number | 10 | every how many frames one is optimized (`quench`) | 1 or more |
| `nanoreactor` | `events` | whole number | 3 | reactions kept per trajectory | 1 or more |
| `nanoreactor` | `path` | text | `neb` | the two-point method between the minima of a reaction | a method of two structures; with `segment` on, `neb` or `dmf` |
| `nanoreactor` | `path_KEY` | text or number | that method's | a setting of that method | its keys |
| `nanoreactor` | `segment` | true or false | on | the frames around the reaction are the first path of the method | `on`, `off` |
| `nanoreactor` | `segment_frames` | whole number | 4 | frames before and after the first frame of the new basin in that path | a whole number |
| `nanoreactor` | `replicas` | whole number | 1 | replicas of a trajectory exchanged along a ladder (1: no exchange) | 1 or more |
| `nanoreactor` | `exchange` | text | `temperature` | what the replicas differ in | `temperature`, `walls` |
| `nanoreactor` | `replica_top` | number | twice the temperature; 2 for `walls` | the top of the ladder: the highest temperature (K), or the factor of `k2` | above the bottom of the ladder |
| `nanoreactor` | `exchange_every` | number | 100 | the time between two exchanges (fs) | above 0 |
| `upward` | `modes` | whole number | 2 | the softest stable modes of a transition state pushed along | 1 or more |
| `upward` | `displacement` | number | 0.1 | the displacement of the start along a mode (Bohr, the largest of an atom; the units of the variables for plain variables) | above 0 |
| `pairs` | `between` | text | set by the name of the run | the method between minima (`method=ds_afir` and the others set it; `method=pairs` needs it) | `ds_afir`, `gsm`, `fsm`, `ieip`, `idpp`, `geodesic` |
| `pairs` | `pairs` | text | `adjacent` | which inputs are joined | `adjacent` (neighbours in the order of the inputs), `all` |
| `pairs` | `pair_neighbors` | whole number | 0 (all) | the nearest known minima a minimum found on the way is paired with | 0 or more |
| `pairs` | `attempts` | whole number | 2 | attempts of one pair (attempt k with 2^(k-1) times the images) | 1 or more |
| `pairs` | `path_KEY` | text or number | that method's | a setting of the two-point method of the name (`dsafir` for `ds_afir`, `gsm`, `fsm`, `ieip`; `neb` along `idpp` or `geodesic`, whose `path` is set) | its keys |
| `connect` | `path` | text | `neb` | the two-point method of a gap | a method of two structures |
| `connect` | `path_KEY` | text or number | that method's | a setting of that method | its keys |
| `connect` | `attempts` | whole number | 2 | attempts of one pair before its weight is infinite | 1 or more |
| `remap` | `path` | text | `neb` | the two-point method that relaxes the first chain of a transition state | a two-point method, `none` (no chain) |
| `remap` | `path_KEY` | text or number | that method's | a setting of that method | its keys |
| `remap` | `peaks` | text | `standing` | the path peaks that become items: those that stand for a transition state, or every one | `standing`, `all` |

### `shared_settings`

The options of `optmain` shared by every step, as their long names: the value as on the
command line (a list of texts, or a text). The command line goes over the block, and a step
block that sets a key itself wins over it ([above](#the-command-line-and-the-file)).

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `shared_settings` | `fix_atoms` | list | none | `-fix`: atoms held fixed | as `optmain` | every step | no |
| `shared_settings` | `projection_constrain` | list | none | `-pc`: hard constraints, the words of `-pc` (`bond`, `fbond`, `angle`, `dihedral`, `oop` and `improper` (2.5.0), `x`, `y`, `z`, `rot`, `eigvec`, `atoms_pair`; with `manual` first, every group with its value; [optimization](optimization.md), "Kinds of `-pc`"); kept by the method of `constraint_method` | as `optmain` | every step | no |
| `shared_settings` | `gradient_fix_atoms` | list | none | `-gfix`: groups of atoms moved rigidly | as `optmain` | every step | no |
| `shared_settings` | `user_constraint` | list | none | `-uc`: constraints of the user | as `optmain` | every step | no |
| `shared_settings` | `variable_cell_fix` | list | none | `-vc_fix`: the held parts of a variable cell | as `optmain` | every step | no |
| `shared_settings` | `user_bias_expression` | list | none | `-ubias`: a bias of an expression | as `optmain` | every step | no |
| `shared_settings` | `artificial_force` | list | none | `-af`: artificial forces on coordinates | as `optmain` | every step | no |
| `shared_settings` | `orientation_bias` | list | none | `-orient`: a bias of the orientation | as `optmain` | every step | no |
| `shared_settings` | `pulling_force` | list | none | `-pull`: a pulling force | as `optmain` | every step | no |
| `shared_settings` | `manual_AFIR` | list | none | `-ma`: a static AFIR bias of the surface of every step, under the pushes of the jobs | as `optmain` | every step | no |
| `shared_settings` | `repulsive_potential` | list | none | `-rp` | as `optmain` | every step | no |
| `shared_settings` | `repulsive_potential_v2` | list | none | `-rpv2` | as `optmain` | every step | no |
| `shared_settings` | `repulsive_potential_gaussian` | list | none | `-rpg` | as `optmain` | every step | no |
| `shared_settings` | `cone_potential` | list | none | `-cp` | as `optmain` | every step | no |
| `shared_settings` | `flux_potential` | list | none | `-fp` | as `optmain` | every step | no |
| `shared_settings` | `keep_pot` | list | none | `-kp`: a harmonic potential of a distance | as `optmain` | every step | no |
| `shared_settings` | `keep_pot_v2` | list | none | `-kpv2` | as `optmain` | every step | no |
| `shared_settings` | `anharmonic_keep_pot` | list | none | `-akp` | as `optmain` | every step | no |
| `shared_settings` | `keep_angle` | list | none | `-ka` | as `optmain` | every step | no |
| `shared_settings` | `keep_angle_v2` | list | none | `-kav2` | as `optmain` | every step | no |
| `shared_settings` | `universal_potential` | list | none | `-up` | as `optmain` | every step | no |
| `shared_settings` | `keep_dihedral_angle` | list | none | `-kda` | as `optmain` | every step | no |
| `shared_settings` | `keep_out_of_plain_angle` | list | none | `-kopa` | as `optmain` | every step | no |
| `shared_settings` | `keep_dihedral_angle_v2` | list | none | `-kdav2` | as `optmain` | every step | no |
| `shared_settings` | `keep_dihedral_angle_cos` | list | none | `-kdac` | as `optmain` | every step | no |
| `shared_settings` | `keep_out_of_plain_angle_v2` | list | none | `-kopav2` | as `optmain` | every step | no |
| `shared_settings` | `void_point_pot` | list | none | `-vpp` | as `optmain` | every step | no |
| `shared_settings` | `bond_range_potential` | list | none | `-brp` | as `optmain` | every step | no |
| `shared_settings` | `well_pot` | list | none | `-wp` | as `optmain` | every step | no |
| `shared_settings` | `wall_well_pot` | list | none | `-wwp` | as `optmain` | every step | no |
| `shared_settings` | `void_point_well_pot` | list | none | `-vpwp` | as `optmain` | every step | no |
| `shared_settings` | `around_well_pot` | list | none | `-awp` | as `optmain` | every step | no |
| `shared_settings` | `spacer_model_potential` | list | none | `-smp` | as `optmain` | every step | no |
| `shared_settings` | `metadynamics` | list | none | `-metad` | as `optmain` | every step | no |
| `shared_settings` | `linear_mechano_force_pot` | list | none | `-lmefp` | as `optmain` | every step | no |
| `shared_settings` | `linear_mechano_force_pot_v2` | list | none | `-lmefpv2` | as `optmain` | every step | no |
| `shared_settings` | `asymmetric_ellipsoidal_repulsive_potential` | list | none | `-aerp` | as `optmain` | every step | no |
| `shared_settings` | `asymmetric_ellipsoidal_repulsive_potential_v2` | list | none | `-aerpv2` | as `optmain` | every step | no |
| `shared_settings` | `soft_body` | list | none | `-softbody` | as `optmain` | every step | no |
| `shared_settings` | `model_ligand` | list | none | `-mlig` | as `optmain` | every step | no |
| `shared_settings` | `nano_reactor_potential` | list | none | `-nrp` | as `optmain` | every step | no |
| `shared_settings` | `update_projection` | text | `on` | `-update_proj`: the projection of the constraints out of the Hessian updates | as `optmain` | every step | no |
| `shared_settings` | `constraint_method` | text | `nullspace` | `-constraint_method`: how the optimizations, IRCs and vibrational analyses keep the constraints: `projection` (a stiff curvature across them) or `nullspace` (the steps and modes within their null space; 2.5.0) | `projection`, `nullspace` | every step | no |

What cannot hold constraints or bias potentials is refused by name: dissociation channels are
switched off (and `channels` given on is refused), and `entrance_structures`,
`method=nanoreactor`, several states, `higher_saddles` and `upward` with constraints, a variable
cell with constraints, and `method_relax=dmf` with constraints are refused; constraints other
than `-fix` on an ONIOM surface and bias potentials on an ONIOM surface are refused
([mapper.md](mapper.md#constraints-and-bias-potentials)).

### The step blocks

A step block takes the long option names of `optmain` (`step2_settings`: of `nebmain`); every
option is listed in [cli_reference.md](cli_reference.md#optmain). The table lists the keys with
a meaning of their own in the mapper: those that the mapper sets or drops, and those of the
surface, which `step1_settings` gives to steps 3 and 4 and to `ts_conformer_settings` where they
do not set them. A model function (`-mf`), forces on the cell (`-vc_afir`), and an eigenvector
constraint are refused in every step.

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `step1_settings` | `saddle_order` | number | 0, set by the mapper | the AFIR optimizations are minimizations; a value of the block is replaced | | step 1 | no |
| `step1_settings` | `manual_AFIR` | list | none | removed with a note: the pushes of every job take its place (as in MultiOptPy); a static AFIR bias of every step is `manual_AFIR` of `shared_settings` or `-ma` | | step 1 | no |
| `step1_settings` | `othersoft` | text | `optmain`'s | `-os`: the calculator of the run | as `optmain` | every step | no |
| `step1_settings` | `usextb` | text | none | `-xtb` | as `optmain` | every step | no |
| `step1_settings` | `usedxtb` | text | none | `-dxtb` | as `optmain` | every step | no |
| `step1_settings` | `pyscf` | true or false | false | `-pyscf` | as `optmain` | every step | no |
| `step1_settings` | `electronic_charge` | number | the line `charge multiplicity` of the input, else 0 | `-elec`: the charge | as `optmain` | every step | no |
| `step1_settings` | `spin_multiplicity` | number | that line, else 1 | `-spin`: the multiplicity | as `optmain` | every step | no |
| `step1_settings` | `unpaired_electrons` | number | none | `-unpaired`: the multiplicity as unpaired electrons | as `optmain` | every step | no |
| `step1_settings` | `excited_state` | number | 0 | `-es`: the root followed; refused with `states` | as `optmain` | every step | no |
| `step1_settings` | `functional` | text | `optmain`'s | `-func` | as `optmain` | every step | no |
| `step1_settings` | `basisset` | text | `optmain`'s | `-bs` | as `optmain` | every step | no |
| `step1_settings` | `sub_basisset` | list | none | `-sub_bs` | as `optmain` | every step | no |
| `step1_settings` | `effective_core_potential` | list | none | `-ecp` | as `optmain` | every step | no |
| `step1_settings` | `dft_grid` | number | `optmain`'s | `-grid` | as `optmain` | every step | no |
| `step1_settings` | `unrestrict` | true or false | false | `-u`: an unrestricted reference | as `optmain` | every step | no |
| `step1_settings` | `calc_option` | list | none | `-calc_opt`: settings of the calculator | as `optmain` | every step | no |
| `step1_settings` | `software_path_file` | text | `./software_path.conf` | `-osp`; `-osp` of `run_mapper` replaces it in the blocks of steps 1, 3 and 4 and in `ts_conformer_settings` | a path | every step | no |
| `step1_settings` | `cpcm_solv_model` | text | none | `-cpcm` | as `optmain` | every step | no |
| `step1_settings` | `alpb_solv_model` | text | none | `-alpb` | as `optmain` | every step | no |
| `step1_settings` | `SET_MEMORY` | text | `optmain`'s | `-mem` | as `optmain` | every step | no |
| `step1_settings` | `N_THREAD` | number | 8 | `-core`: threads, shared among the jobs that run at the same time | as `optmain` | every step | no |
| `step1_settings` | `oniom_flag` | list | none | `-oniom`: an ONIOM surface ([oniom.md](oniom.md)) | as `optmain` | every step | no |
| `step1_settings` | `oniom_middle` | list | none | `-oniom_middle` | as `optmain` | every step | no |
| `step1_settings` | `oniom_options` | list | none | `-oniom_opt` | as `optmain` | every step | no |
| `step1_settings` | `model_function` | list | none | `-mf`: refused by the mapper (several surfaces are `states`) | none | every step | no |
| `step1_settings` | `variable_cell` | true or false | false | `-vc`: a variable cell | as `optmain` | every step | no |
| `step1_settings` | `variable_cell_pressure` | number | `optmain`'s | `-vc_pressure` (GPa) | as `optmain` | every step | no |
| `step1_settings` | `variable_cell_weight` | number | `optmain`'s | `-vc_weight` | as `optmain` | every step | no |
| `step2_settings` | `NSTEP` | number | 30; 60 with `method_relax=dmf` | the iterations of the chain relaxation | 1 or more | step 2 | no |
| `step2_settings` | `use_model_hessian` | text | `lindh2007d3` | the model Hessian of the steps of the images; `none`: steps along the forces alone | as `nebmain` | step 2 | no |
| `step2_settings` | `calc_exact_hess` | number | none | the calculator's Hessians in place of the model | as `nebmain` | step 2 | no |
| `step2_settings` | `neb_options` | list | none | further settings of the chain (`tolerance=3e-4`, the force below which the chain stops, ...) | as `nebmain` | step 2 | no |
| `step3_settings` | `saddle_order` | number | 1, set by the mapper | the guesses are optimized to first-order saddle points | | step 3 | no |
| `step3_settings` | `calc_exact_hess` | number | 5 | an exact Hessian every this many steps; when it is given, the crossing searches take it too | 1 or more | step 3 | no |
| `step3_settings` | `opt_method` | list | `optmain`'s | the optimizer of the transition states; when it is given, the crossing searches take it too, otherwise they run `rsirfo_block_fsb` without exact Hessians | as `optmain` | step 3 | no |
| `step4_settings` | `intrinsic_reaction_coordinates` | list | `["0.1", "300", "lqa"]` | the IRC: the step size, the largest number of steps, the method | as `optmain -irc` | step 4 (IRC) | no |
| `step4_settings` | `step4b_opt_method` | list | `["rsirfo_block_fsb"]` | the optimizer of the minimizations (the ends of an IRC, the inputs); no option of `optmain`, it leaves the block before `optmain` reads it | as `opt_method` | step 4 (minimizations) | no |
| `step4_settings` | `opt_method` | list | | replaced by `step4b_opt_method` in the minimizations | | step 4 | no |
| `step4_settings` | `calc_exact_hess` | number | none | the exact Hessians of the minimizations and of the IRC; when it is given, `irc_hessians` gives none | 1 or more | step 4 | no |
| `step4_settings` | `saddle_order` | number | 0 for the minimizations, set by the mapper | | | step 4 | no |
| `ts_conformer_settings` | `ts_conformers` | true or false | true, set by the mapper | the search of `confsearch -tsconf` | | `ts_conformers` | no |
| `ts_conformer_settings` | `confsearch_options` | list | `seed=` the seed of the run, added unless given | the settings of the search (`-cs_opt`); the check of the reaction by an IRC inside the search is off, since the mapper runs the IRC of every conformer itself | as `confsearch` | `ts_conformers` | no |
