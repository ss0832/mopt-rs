# The settings file of `run_autots`

`run_autots` reads its settings from one JSON file (`-cfg config.json`; `./config.json` when
`-cfg` is not given), MultiOptPy's format with the additions of mopt-rs. This page lists every
key of that file: the blocks and the steps they belong to, how the command line goes over the
file, the spellings that are taken, two examples, and a table of every key. What the four steps
do is told in [reaction_paths.md](reaction_paths.md#automated-transition-state-search-run_autots);
the options of the command line are in
[cli_reference.md](cli_reference.md#run_autots). The files of `run_mapper` and `run_automecp`
have pages of their own: [settings_mapper.md](settings_mapper.md) and
[settings_automecp.md](settings_automecp.md).

`crates/mopt-rs/src/cli/settings_docs_tests.rs` compares the tables of this page with the keys
the code reads and runs every example below through the reader of the command.

## The structure of the file

The file is one JSON object. Its blocks, and the steps each one sets:

| Block | Step | Read as |
|---|---|---|
| `step1_settings` | step 1, the first path, by the method `step1_method` names: `afir_ts` (`optmain` with the AFIR push `manual_AFIR` or another bias potential), `bitss` (`optmain -mf bitss`), `se_gsm` and `gnt` from one structure and `ds_afir`, `gsm`, `fsm`, `ieip`, `2pshs`, `gnt`, `lmm`, `dimer`, `spm` between two (a search of `ieipmain`), `idpp` and `geodesic` (the chain of `nebmain` along that interpolation, evaluated once) | the long option names of `optmain`, `ieipmain` or `nebmain`, by the method |
| `step2_settings` | step 2, the path relaxed from the first path: `nebmain` (`step2_method` `chain`, the default), or BITSS between the two ends of the first path (`step2_method` `bitss`, `optmain -mf bitss`); the highest `top_n_candidates` maxima are the candidates | the long option names of `nebmain`, or of `optmain` with `bitss` |
| `step3_settings` | step 3, every candidate optimized to a transition state (`optmain -order 1`), with a vibrational analysis | the long option names of `optmain` |
| `step4_settings` | step 4, the IRC of every transition state (`optmain -order 1` with `intrinsic_reaction_coordinates`; `ircmain` with `--skip_to_step4`) and the minimizations of its two ends (`step4b_opt_method`) | the long option names of `optmain`, and `step4b_opt_method` |
| `shared_settings` | the constraints and bias potentials of every step, merged into every step block and every run of a `workflow` | the long option names of the shared options |
| `workflow` | which steps run, how often, and with which changes of their settings each time (MultiOptPy's AutoTS v2) | a list of entries |
| the other keys | `work_dir`, `top_n_candidates`, `step1_method`, `step2_method`, `check_frequencies`, `html_report`, `skip_step1`, `run_step4`, `skip_to_step4` | the table [Top level](#top-level) |

**What a file must have (2.4.0).** No block is required: a step whose block is absent is
skipped (without step 1 the input is the path; without step 2 the first path is evaluated once
on the surface of step 3 and its maxima are the candidates; without step 3 the run ends with
the candidates; without step 4 there is no IRC). A run with step 1 names its method,
`step1_method`; there is no default (up to 2.3.0 it was the AFIR push), but `-ma` on the command
line names `afir_ts`. Step 4 runs with `--run_step4` (or `"run_step4": true`) and needs
`intrinsic_reaction_coordinates` in `step4_settings`. With a `workflow` block, its entries
decide which steps run.

**Every step on its own surface.** Each step block names its own surface: a step block without
`othersoft` runs on the default calculator of its command (`optmain`'s), not on that of another
step. The charge and multiplicity of the line `charge multiplicity` of the input file go into
every step block that gives none. Before it starts, the run compares the surfaces of steps 3
and 4 (with `--run_step4`) and of steps 2 and 3, and warns where they differ; it goes on in any
case ([reaction_paths.md](reaction_paths.md#steps-3-and-4-on-different-surfaces)).

## The command line and the file

The defaults come first, the settings file goes over them, and the command line over the file:

| Option | Key | How |
|---|---|---|
| `-ma` | `manual_AFIR` of `step1_settings` | replaces it; with a `workflow` block, the `manual_AFIR` of every run of step 1 (the log says so); it names `step1_method` `afir_ts` when the file names none, and it makes step 1 run without `step1_settings` |
| `-n` | `top_n_candidates` | over the file |
| `--skip_step1`, `--run_step4`, `--skip_to_step4` | `skip_step1`, `run_step4`, `skip_to_step4` | either turns it on |
| `-fix`, `-pc`, `-gfix`, `-uc`, `-kp`, `-ubias`, ... | the keys of `shared_settings` | over `shared_settings`; `-ma` is the push of step 1, not a shared option |
| `-osp` | `software_path_file` of every step block and every run of `workflow` | given, it goes over the blocks (2.4.0; before, it was read and not used); not given, every step reads `software_path_file` of its block (`./software_path.conf` when it gives none) |

**The shared options.** The hard constraints and static bias potentials of the command line
replace the values of the same keys in `shared_settings` (the log says so); the shared values
are merged into every step block and every run of a `workflow` block, where a key that a block
sets itself wins (the log says so, and the comparison of the surfaces names the difference).
`manual_AFIR` in `shared_settings` is refused (the AFIR of `run_autots` is the push of step 1),
and so is `variable_cell_fix` (the chain of step 2 has no variable cell)
([reaction_paths.md](reaction_paths.md#constraints-and-bias-potentials-of-every-step)).

**A restart.** `run_autots --restart WORK_DIR` reads the options of the run from
`WORK_DIR/settings.json`, which names the settings file as the run read it,
`WORK_DIR/autots_config.json`; the run is made again in that directory, with the evaluations of
the run before taken from its journals where its steps ask for them again. `--config FILE`
cannot be given with `--restart`.

## Names and spellings

- **`step1_method`**: letters in any case, and `-` and `_` do not count: `afir_ts`, `afir`,
  `AFIR-TS` and `bias` are one method, `se_gsm`, `segsm` and `SE-GSM` another, `ds_afir`,
  `dsafir` and `DS-AFIR` a third. The names: `afir_ts`, `se_gsm`, `gnt`, `ds_afir`, `gsm`,
  `fsm`, `ieip`, `2pshs`, `lmm`, `dimer`, `spm`, `idpp`, `geodesic`, `bitss`.
- **`step2_method`**: `chain` (also `neb`) or `bitss`, as written.
- **`workflow`**: the steps are `step1` to `step4`, as written; `mode` is `sequential` or
  `independent`.
- **Switches** of the top level (`check_frequencies`, `html_report`, `skip_step1`, `run_step4`,
  `skip_to_step4`): JSON `true` or `false`, or the words `true`, `on`, `yes`, `1` and `false`,
  `off`, `no`, `0`, `none` in any case, as `run_mapper` reads its switches; another value is
  refused (2.4.0; before, it was not read and the default held).
- **MultiOptPy's keys are read as they are**: `work_dir`, `top_n_candidates`, the step blocks
  with the long option names of the commands, `workflow` with `step`, `enabled`, `repeat`,
  `repeat_settings`, `settings_key` and `param_override`, and `skip_step1`, `run_step4`,
  `skip_to_step4`. MultiOptPy's `initial_mol_file` and `software_path_file_source` are not read
  (the input is the argument of the command; the file of program paths is `software_path_file`
  of every step block). The keys of `run_mapper` (`mapper_settings`, `ts_conformer_settings`)
  are reported and not used, so that one file can serve both commands; any other key of the
  top level is refused with the list of the known ones (2.4.0; before, it was passed over in
  silence).
- **The step blocks** take the long option names (`"opt_method"`); their reader also takes a
  flag (`"opt"`, `"-opt"`), but the shared options, `manual_AFIR` and the keys of the table of
  the step blocks are looked up by their long names, so give the long names.

## A minimal file

```json
{
  "step1_method": "afir_ts",
  "step1_settings": {"othersoft": "gfn1xtb", "manual_AFIR": ["150", "1", "5"]},
  "step2_settings": {"othersoft": "gfn1xtb"},
  "step3_settings": {"othersoft": "gfn1xtb"}
}
```

Atoms 1 and 5 pushed together at 150 kJ/mol, the path relaxed by `nebmain`, and the three
highest candidates optimized to transition states, every step on the built-in GFN1-xTB; no
step 4.

## A full file

```json
{
  "work_dir": "autots_run",
  "top_n_candidates": 3,
  "step1_method": "afir_ts",
  "step2_method": "chain",
  "check_frequencies": true,
  "html_report": true,
  "run_step4": true,
  "shared_settings": {"keep_pot": ["0.5", "1.5", "1,2"]},
  "step1_settings": {"othersoft": "gfn1xtb", "electronic_charge": 0, "spin_multiplicity": 1,
                     "manual_AFIR": ["150", "1", "5"], "NSTEP": 300},
  "step2_settings": {"othersoft": "gfn1xtb", "NSTEP": 30},
  "step3_settings": {"othersoft": "gfn1xtb", "opt_method": ["rsirfo_block_bofill"],
                     "calc_exact_hess": 5, "NSTEP": 200},
  "step4_settings": {"othersoft": "gfn1xtb",
                     "intrinsic_reaction_coordinates": ["0.1", "300", "lqa"],
                     "step4b_opt_method": ["rsirfo_block_fsb"], "NSTEP": 400},
  "workflow": [
    {"step": "step1"},
    {"step": "step2", "repeat": 2, "repeat_settings": [
        {"param_override": {"NSTEP": 10, "DMF": true}},
        {"param_override": {"NSTEP": 15}}]},
    {"step": "step3"},
    {"step": "step4"}
  ]
}
```

The same push, the path relaxed twice (the direct MaxFlux method, then the chain of
`nebmain`), the transition states with an exact Hessian every five steps, and step 4 with the
IRC and the minimizations of its ends; `keep_pot` of `shared_settings` holds the distance of
atoms 1 and 2 near 1.5 Angstrom in every step and every run.

**Hard constraints and their method.** A distance held at 1.5 Angstrom in every step, and
every optimization, IRC and vibrational analysis taking its steps and modes within the null
space of the constraints (2.5.0, the default; [optimization](optimization.md), "How the hard
constraints are kept"):

```json
{
  "step1_method": "afir_ts",
  "shared_settings": {"projection_constrain": ["manual", "bond", "1,2", "1.5"],
                      "constraint_method": "nullspace"},
  "step1_settings": {"othersoft": "gfn1xtb", "manual_AFIR": ["150", "1", "5"]},
  "step2_settings": {"othersoft": "gfn1xtb"},
  "step3_settings": {"othersoft": "gfn1xtb"}
}
```

`projection_constrain` takes the words of `-pc` as a list of strings, a group after another
(`["bond", "1,2", "oop", "3,1,4,5"]`; with `manual`, every group has its value:
`["manual", "bond", "1,2", "1.5", "manual", "oop", "3,1,4,5", "20"]`). `constraint_method` is
`nullspace` (the default from 2.5.0) or `projection`; a step that sets it in its own block wins.

## Every key

The columns: the block, the key, its type, the default, what it does, the values it takes,
the step where it acts, and whether a file must have it (2.4.0).

### Top level

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| (top level) | `step1_settings` | object | none (step 1 skipped, the input is the path) | the settings of step 1 | the options of the command of `step1_method` | step 1 | no |
| (top level) | `step2_settings` | object | none (the first path evaluated once) | the settings of step 2 | the options of `nebmain` (`optmain` with `step2_method` `bitss`) | step 2 | no |
| (top level) | `step3_settings` | object | none (the run ends with the candidates) | the settings of step 3 | the options of `optmain` | step 3 | no |
| (top level) | `step4_settings` | object | none (no IRC) | the settings of step 4 | the options of `optmain`, `step4b_opt_method` | step 4 | no; with `run_step4` it needs `intrinsic_reaction_coordinates` |
| (top level) | `shared_settings` | object | empty | the constraints and bias potentials of every step ([below](#shared_settings)) | the shared options | every step | no |
| (top level) | `workflow` | list | none (the four steps once each) | which steps run, how often, and with which settings ([below](#workflow)) | a list of entries | every step | no |
| (top level) | `step1_method` | text | none | the method of the first path | `afir_ts`, `se_gsm`, `gnt`, `ds_afir`, `gsm`, `fsm`, `ieip`, `2pshs`, `lmm`, `dimer`, `spm`, `idpp`, `geodesic`, `bitss` | step 1 | yes, when step 1 runs (but with `-ma`) |
| (top level) | `step2_method` | text | `chain` | how the path of step 2 is made | `chain` (also `neb`), `bitss` | step 2 | no |
| (top level) | `work_dir` | text | `autots_workflow` | (MultiOptPy) the work directory, relative to the directory of the run | a path | the files | no |
| (top level) | `top_n_candidates` | number | 3 | (MultiOptPy) the candidates of step 2 that go to step 3, the highest first (`-n` goes over it) | 1 or more | step 2 | no |
| (top level) | `check_frequencies` | true or false | true | the vibrational analysis of the transition states of step 3 and the check of the ends of step 4 | `true`, `false` | steps 3 and 4 | no |
| (top level) | `html_report` | true or false | true | `autots_report.html` | `true`, `false` | the files | no |
| (top level) | `afir_symmetry_break` | text, number or true/false | `off` | with `on`, the input of a bias-driven step 1 (`-ma`, `manual_AFIR`) that has a point group (within 1e-2 Bohr) is displaced by 0.01 Angstrom (RMS per atom, without rigid motions) before the push, so that a push along a symmetric direction can leave the symmetry; the copy is no stationary point and is not kept on its own (a temporary file removed after step 1), the input is unchanged, and the path that step 2 relaxes (`<stem>_step1_path.xyz`) begins at the input itself, the copy its second frame; inputs without symmetry, with constraints or a variable cell are taken as they are (2.4.0) | `on`, `off`, a displacement in Angstrom (above 0, at most 0.1) | step 1 | no |
| (top level) | `skip_step1` | true or false | false | (MultiOptPy) the input is the path; step 1 does not run (`--skip_step1`) | `true`, `false` | step 1 | no |
| (top level) | `run_step4` | true or false | false | (MultiOptPy) step 4 runs (`--run_step4`) | `true`, `false` | step 4 | no |
| (top level) | `skip_to_step4` | true or false | false | (MultiOptPy) the input is a transition state; only step 4 runs, with `ircmain` (`--skip_to_step4`) | `true`, `false` | step 4 | no |
| (top level) | `initial_mol_file` | any | | MultiOptPy's input file: not read (the input is the argument of the command) | | | no |
| (top level) | `software_path_file_source` | any | | MultiOptPy's file of program paths: not read (`software_path_file` of every step block) | | | no |

### `workflow`

A list of entries; an entry names a step, and only the steps listed run. Each run of a step
takes its block (or `settings_key`) with `param_override` of its entry of `repeat_settings` laid
over it ([reaction_paths.md](reaction_paths.md#several-runs-of-a-step-workflow-multioptpys-autots-v2)).

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `workflow` entry | `step` | text | none | the step of the entry | `step1`, `step2`, `step3`, `step4` | that step | yes |
| `workflow` entry | `enabled` | true or false | true | `false` leaves the entry out | `true`, `false` | that step | no |
| `workflow` entry | `repeat` | whole number | 1 | the runs of the step | 1 or more | that step | no |
| `workflow` entry | `repeat_settings` | list | none | the changes of each run, in order; a list shorter than `repeat` gives its last entry to the runs after it | at most `repeat` objects | that step | no |
| `workflow` entry | `settings_key` | text | `<step>_settings` | the block the settings of the runs come from | a key of the file that holds an object | that step | no |
| `workflow` entry | `mode` | text | `sequential` | step 2: every run starts from the path of the run before it, or (`independent`) from the first path, the candidates of all runs going on | `sequential`, `independent` | step 2 | no |
| `repeat_settings` entry | `param_override` | object | none | the keys laid over the block for that run | the keys of the block | that run | no |

Step 1 runs one after the other from the end of the run before; step 3 takes up in a later run
the candidates that have no transition state yet; step 4 runs once, with its first settings.

### `shared_settings`

The options shared by every step, as their long names: the value as on the command line (a
list of texts, or a text). The command line goes over the block, and a step block that sets a
key itself wins over it.

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `shared_settings` | `fix_atoms` | list | none | `-fix`: atoms held fixed | as `optmain` | every step | no |
| `shared_settings` | `projection_constrain` | list | none | `-pc`: hard constraints, the words of `-pc` (`bond`, `fbond`, `angle`, `dihedral`, `oop` and `improper` (2.5.0), `x`, `y`, `z`, `rot`, `eigvec`, `atoms_pair`; with `manual` first, every group with its value; [optimization](optimization.md), "Kinds of `-pc`"), held at the values of the input of the run in every step; kept by the method of `constraint_method` | as `optmain` | every step | no |
| `shared_settings` | `gradient_fix_atoms` | list | none | `-gfix`: groups of atoms moved rigidly | as `optmain` | every step | no |
| `shared_settings` | `user_constraint` | list | none | `-uc`: constraints of the user | as `optmain` | every step | no |
| `shared_settings` | `variable_cell_fix` | list | none | `-vc_fix`: refused (the chain of step 2 has no variable cell) | none | | no |
| `shared_settings` | `user_bias_expression` | list | none | `-ubias` | as `optmain` | every step | no |
| `shared_settings` | `artificial_force` | list | none | `-af` | as `optmain` | every step | no |
| `shared_settings` | `orientation_bias` | list | none | `-orient` | as `optmain` | every step | no |
| `shared_settings` | `pulling_force` | list | none | `-pull` | as `optmain` | every step | no |
| `shared_settings` | `manual_AFIR` | list | none | refused: the AFIR of `run_autots` is the push of step 1 (`-ma`, or `manual_AFIR` of `step1_settings`) | none | | no |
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

### The step blocks

A step block takes the long option names of the command of its step (every option is listed in
[cli_reference.md](cli_reference.md#optmain)); a key that the command does not have is refused
when the step starts. The table lists the keys with a meaning of their own in `run_autots`:
those that the workflow reads, sets, or drops.

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| every step block | `othersoft` | text | the command's (`optmain`: `pyscf`) | the calculator of that step; no step takes it from another | as `optmain` | that step | no |
| every step block | `electronic_charge` | number | the line `charge multiplicity` of the input, else the command's | the charge of that step | as `optmain` | that step | no |
| every step block | `spin_multiplicity` | number | that line (unless `unpaired_electrons` is given), else the command's | the multiplicity of that step | as `optmain` | that step | no |
| every step block | `unpaired_electrons` | number | none | the multiplicity as unpaired electrons; the line of the input then gives no multiplicity | as `optmain` | that step | no |
| `step1_settings` | `manual_AFIR` | list | none | the AFIR push of `afir_ts` (`-ma` replaces it); `afir_ts` without it or another bias potential is refused | as `optmain -ma` | step 1 (`afir_ts`) | with `afir_ts` (or another bias) |
| `step1_settings` | `use_se_gsm` | list | none | the driving coordinates of `se_gsm` (`["ADD 1 6"]`) | as `ieipmain -se_gsm` | step 1 (`se_gsm`) | with `se_gsm` |
| `step1_settings` | `gnt_vec` | text | none | the bonds that `gnt` from one structure shortens (`"1,6"`) | as `ieipmain -gnt_vec` | step 1 (`gnt`) | with `gnt` from one structure |
| `step1_settings` | `ieip_options` | list | none | further settings of the search of `ieipmain` (`figures=off`, `gnt_stop=1.1`) | as `ieipmain -ieip_opt` | step 1 (the methods of `ieipmain`) | no |
| `step1_settings` | `partition` | number | 10 | the images of the chain of `idpp` and `geodesic` | 1 or more | step 1 (`idpp`, `geodesic`) | no |
| `step1_settings` | `neb_options` | list | none | further settings of that chain; `path=...` is refused (the method sets it) | as `nebmain -neb_opt` | step 1 (`idpp`, `geodesic`) | no |
| `step2_settings` | `DMF` | true or false | false | the direct MaxFlux method (`nebmain -dmf`) in place of the chain | `true`, `false` | step 2 (`chain`) | no |
| `step2_settings` | `NSTEP` | number | `nebmain`'s | the iterations of the chain | 1 or more | step 2 | no |
| `step3_settings` | `saddle_order` | number | 1, set by the workflow | the candidates are optimized to first-order saddle points | | step 3 | no |
| `step3_settings` | `frequency_analysis` | true or false | true while `check_frequencies` is on, set by the workflow | the vibrational analysis of every transition state | | step 3 | no |
| `step4_settings` | `intrinsic_reaction_coordinates` | list | none | the IRC: the step size, the largest number of steps, the method (`["0.1", "300", "lqa"]`) | as `optmain -irc` | step 4 | yes, for step 4 |
| `step4_settings` | `step4b_opt_method` | list | `["rsirfo_block_fsb"]` | the optimizer of the two ends of the IRC; no option of `optmain`, it leaves the block before `optmain` reads it | as `opt_method` | step 4 (the ends) | no |
| `step4_settings` | `mode_kill` | true or false | true while `check_frequencies` is on | an end that converged with an imaginary mode is left along it and optimized on | `true`, `false` | step 4 (the ends) | no |
| `step4_settings` | `mode_kill_method` | text | `classic` while `check_frequencies` is on | how the optimization of an end goes on after the mode kill | as `optmain -modekill_method` | step 4 (the ends) | no |
| `step4_settings` | `frequency_analysis` | true or false | true while `check_frequencies` is on | the check of every end by its Hessian | `true`, `false` | step 4 (the ends) | no |
| `step4_settings` | `initial_hessian` | text | none | with `--skip_to_step4`, the Hessian of the input that the start of the IRC is judged by; not given to the ends | as `optmain -ih` | step 4 | no |
| `step4_settings` | `saddle_order` | number | 1 for the IRC and 0 for the ends, set by the workflow | | | step 4 | no |
