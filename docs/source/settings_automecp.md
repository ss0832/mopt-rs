# The settings file of `run_automecp`

`run_automecp` reads its settings from one JSON file (`-cfg config.json`; `./config.json` when
`-cfg` is not given; the file must exist). The command makes a run of the reaction-network
mapper on two electronic states from it, so most of its settings are those of `run_mapper`.
This page lists every key of the file: the blocks and the steps they belong to, how the command
line goes over the file, the spellings that are taken, two examples, and a table of every key.
What the search does is told in [mapper.md](mapper.md#one-reaction-run_automecp); the options
of the command line are in [cli_reference.md](cli_reference.md#run_automecp), and the keys of
the mapper on [settings_mapper.md](settings_mapper.md).

`crates/mopt-rs/src/cli/settings_docs_tests.rs` compares the tables of this page with the keys
the code reads and runs every example below through the reader of the command.

## The structure of the file

The file is one JSON object; a key that is not in the table [Top level](#top-level) is refused.
Its blocks, the steps they belong to, and the block of the mapper run each one becomes (the
command writes the settings of that run to `RUN_DIR/mapper_config.json`):

| Block | Step | Block of the mapper run |
|---|---|---|
| `step1_settings` | step 1: from the input as it is given, every AFIR push gives a path towards the crossing points of the two states; and the surface (the calculator and its settings, the charge and multiplicity of the first state) | `step1_settings` (without `excited_state`, which is the root of the first state) |
| `step2_settings` | step 2: every candidate of a path is optimized to a crossing point by the gradient projection without the force | `step3_settings` |
| `step3_settings` | step 3: from every crossing point a meta-IRC runs down on each of the two states, and its end is minimized | `step4_settings` (an empty block when it is absent, with `crossing_descend` off) |
| `manual_AFIR` | the pushes of step 1 | `crossing_pushes` of `mapper_settings` |
| `state2` | the second state | `states` of `mapper_settings`, after the first state |
| `crossing_afir` | the kind of AFIR path | `crossing_afir` of `mapper_settings` |
| `mapper_settings` | further settings of the mapper run | `mapper_settings` |

**The input is taken as given.** The pushes start from the input structure as it is: its
energy on its own state is computed, and it is not minimized first (2.4.0; up to 2.3.0 it was
minimized with the settings of step 3). No setting changes this; `run_mapper` always minimizes
its inputs. The mapper run searches no transition states (`ts_states=none`) and has crossing
tasks from the input alone (`crossing_from=inputs`).

**What a file must have (2.4.0).** `step1_settings` and `step2_settings` (an empty block `{}`
takes the defaults; a file without one of them is refused with its name), the pushes
(`manual_AFIR`, or `-ma`), and the second state (`state2`, or `-state2`). Without
`step3_settings` step 3 is skipped: the crossing points are kept without the meta-IRC and the
minimizations.

**One surface.** As in `run_mapper`, the keys of the surface are given once in
`step1_settings`, and steps 2 and 3 take them where they do not set them; steps that differ
there are refused. The file has no `shared_settings`, and the mapper refuses constraints and
bias potentials with several states (so `constraint_method` of a step block has nothing to act
on here). A crossing point within hard constraints is searched with `optmain -mf opt_mesx`
(or `opt_meci`) and `-pc`, `-fix`, `-uc`, with either method of `-constraint_method`
([optimization](optimization.md), "Crossing points within constraints").

## The command line and the file

The defaults come first, the settings file goes over them, and the command line over the file:

| Option | Key | How |
|---|---|---|
| `-ma GAMMA FRAGMENT1 FRAGMENT2 ...` | `manual_AFIR` | replaces it |
| `-state2 CHARGE MULTIPLICITY [ROOT]` | `state2` | replaces it |
| `-root1 N` | `excited_state` of `step1_settings` | the root of the first state; a root here and another in the block are refused |
| `-afir` | `crossing_afir` | over the file |
| `-map_opt KEY=VALUE ...` | the keys of `mapper_settings` of `run_mapper` (those it takes in `-map_opt`) | over `mapper_settings`; `states`, `crossing_pushes`, `crossing_from`, `ts_states` and `crossing_afir` are refused here |
| `--output_dir` | the run directory | `automecp_output` when it is not given |

**What the command sets in the mapper run.** `states` (the first state, then `state2`),
`crossing_pushes` (the pushes), `crossing_from=inputs`, `ts_states=none`, and `crossing_afir`
when it is given: in `mapper_settings` of the file these are refused unless they say the same.
`channels` is off and `method` is `afir_ts` unless `mapper_settings` gives them, and without
`step3_settings` `crossing_descend` is off (`crossing_descend` on in `mapper_settings` is then
refused).

**A restart.** `run_automecp --restart RUN_DIR` goes on with the settings the run recorded:
`RUN_DIR/settings.json` (the options of the command), and the settings of its mapper run in
`RUN_DIR/mapper` (`settings.json` and `config_snapshot.json`). Every option given with it that
differs from those the run started with (the input, `-cfg`, `-ma`, `-state2`, `-root1`, `-afir`,
`-map_opt`) is not used, and a warning names it. A new run in a directory that exists is
refused.

## Names and spellings

- **`manual_AFIR`** and **`state2`**: lists of numbers or texts (`["150", "1,4", "5,6"]`,
  `[0, 3]`); the pushes are triples of the force parameter (kJ/mol) and the atoms of two
  fragments (from 1, `,` and `-`), as `-ma` of `optmain`.
- **`crossing_afir`**: a text, `gp`, `model` or `both` (the words of `crossing_afir` of the
  mapper).
- **A setting the command makes** agrees with `mapper_settings` when the two read the same
  without spaces and in any case (`"0,1;0,3"` and `"0, 1; 0, 3"`).
- **The keys of `mapper_settings`** and their spellings are those of `run_mapper`
  ([settings_mapper.md](settings_mapper.md#names-and-spellings)).
- **The step blocks** take the long option names of `optmain`, as in `run_mapper`.

## A minimal file

```json
{
  "step1_settings": {"othersoft": "gfn1xtb"},
  "step2_settings": {},
  "manual_AFIR": ["150", "1,4", "5,6"],
  "state2": [0, 3]
}
```

The crossing points of the singlet of the input and the triplet reached by pushing the
fragments (atoms 1 and 4) and (atoms 5 and 6) together, with the built-in GFN1-xTB; no meta-IRC
from them (no `step3_settings`).

## A full file

```json
{
  "step1_settings": {"othersoft": "gfn1xtb", "electronic_charge": 0, "spin_multiplicity": 1,
                     "NSTEP": 300},
  "step2_settings": {"opt_method": ["rsirfo_block_fsb"], "NSTEP": 200},
  "step3_settings": {"intrinsic_reaction_coordinates": ["0.1", "300", "lqa"],
                     "step4b_opt_method": ["rsirfo_block_fsb"], "NSTEP": 400},
  "manual_AFIR": ["150", "1,4", "5,6"],
  "state2": [0, 3],
  "crossing_afir": "gp",
  "mapper_settings": {"crossing_step": 0.05, "crossing_gap": 0.001,
                      "crossing_seam_check": true, "rng_seed": 7, "workers": 1}
}
```

The same pushes, the force on the gradient projection of the two states, a smaller largest step
of the paths and searches (0.05 Angstrom), the optimizer of the crossing points named in
`step2_settings` (the crossing searches then take it), and the meta-IRC of step 3 with the
minimizations of its ends.

## Every key

The columns: the block, the key, its type, the default, what it does, the values it takes,
the step where it acts, and whether a file must have it (2.4.0).

### Top level

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| (top level) | `step1_settings` | object | none | the AFIR paths and the surface, the charge and multiplicity of the first state | the options of `optmain` | step 1, every step | yes |
| (top level) | `step2_settings` | object | none | the optimizations of the crossing points | the options of `optmain` | step 2 | yes |
| (top level) | `step3_settings` | object | none (step 3 skipped) | the meta-IRC and the minimizations of its ends | the options of `optmain`, `step4b_opt_method` | step 3 | no |
| (top level) | `manual_AFIR` | list | none | the AFIR pushes: triples of the force parameter (kJ/mol) and two fragments (`-ma` replaces it) | `["150", "1,4", "5,6"]` | step 1 | yes, unless `-ma` is given |
| (top level) | `state2` | list | none | the second state: charge, multiplicity, and root (0 when it is not given; `-state2` replaces it) | `[0, 3]` (MECP with the triplet), `[0, 1, 1]` (MECI with the first excited singlet) | every step | yes, unless `-state2` is given |
| (top level) | `crossing_afir` | text | the mapper's (`gp`) | the kind of AFIR path (`-afir` goes over it) | `gp`, `model`, `both` | step 1 | no |
| (top level) | `mapper_settings` | object | empty | further settings of the mapper run: the keys of `mapper_settings` of `run_mapper` ([settings_mapper.md](settings_mapper.md#mapper_settings)) | those keys | every step | no |

### `mapper_settings`

`mapper_settings` takes every key of `mapper_settings` of `run_mapper`
([settings_mapper.md](settings_mapper.md#mapper_settings)). The keys that the command makes or
sets itself:

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `mapper_settings` | `states` | text | the first state; `state2` | made by the command: the state of `step1_settings` (with `-root1`) and the second state | the same value, or left out | every step | no |
| `mapper_settings` | `crossing_pushes` | text | the pushes | made by the command from `manual_AFIR` (`-ma`) | the same value, or left out | step 1 | no |
| `mapper_settings` | `crossing_from` | text | `inputs` | made by the command: the crossing tasks of the input alone | `inputs`, or left out | step 1 | no |
| `mapper_settings` | `ts_states` | text | `none` | made by the command: no search for transition states | `none`, or left out | the jobs | no |
| `mapper_settings` | `crossing_afir` | text | the mapper's (`gp`) | made by the command from `crossing_afir` (`-afir`) when that is given | the same value, or left out | step 1 | no |
| `mapper_settings` | `channels` | true or false | false | separated molecules are a start like any, not a dissociation channel, unless given | `true`, `false` | step 3 | no |
| `mapper_settings` | `method` | text | `afir_ts` | the way of exploring of the mapper run; with `ts_states=none` only the crossing tasks of the pushes run | a method of `run_mapper` | the jobs | no |
| `mapper_settings` | `crossing_descend` | true or false | true; false without `step3_settings` | the meta-IRC from every crossing point and the minimization of its end | `false` without `step3_settings` | step 3 | no |

### The step blocks

A step block takes the long option names of `optmain` ([cli_reference.md](cli_reference.md#optmain))
and is read as the block of the mapper run that it becomes
([settings_mapper.md](settings_mapper.md#the-step-blocks)). The keys with a meaning of their
own in `run_automecp`:

| Block | Key | Type | Default | Meaning | Allowed values | Acts in | Required |
|---|---|---|---|---|---|---|---|
| `step1_settings` | `electronic_charge` | number | the line `charge multiplicity` of the input, else 0 | the charge of the first state | a whole number | every step | no |
| `step1_settings` | `spin_multiplicity` | number | that line, else 1 | the multiplicity of the first state | 1 or more; it must agree with `unpaired_electrons` | every step | no |
| `step1_settings` | `unpaired_electrons` | number | none | the multiplicity of the first state as unpaired electrons (multiplicity minus 1) | 0 or more | every step | no |
| `step1_settings` | `excited_state` | number | 0 | the root of the first state (`-root1` is the same); it leaves the block | 0 or more | every step | no |
| `step1_settings` | `othersoft` | text | `optmain`'s | the calculator of both states | as `optmain` | every step | no |
| `step2_settings` | `opt_method` | list | `rsirfo_block_fsb` | the optimizer of the crossing points; without it and `calc_exact_hess` the crossing searches run `rsirfo_block_fsb` without exact Hessians | as `optmain` | step 2 | no |
| `step2_settings` | `calc_exact_hess` | number | none | exact Hessians of the optimizations of the crossing points | 1 or more | step 2 | no |
| `step2_settings` | `mode_kill` | true or false | true (false with `crossing_seam_check` off) | from a crossing point that is a saddle point on the seam (`SSP`, `2SSP`, ...) the search goes on down the seam; the saddle point is kept | `true`, `false` | step 2 | no |
| `step3_settings` | `intrinsic_reaction_coordinates` | list | `["0.1", "300", "lqa"]` | the meta-IRC: the step size, the largest number of steps, the method | as `optmain -irc` | step 3 | no |
| `step3_settings` | `step4b_opt_method` | list | `["rsirfo_block_fsb"]` | the optimizer of the ends of the meta-IRC | as `opt_method` | step 3 | no |
