# Quick start

This page runs the commands of mopt-rs on small examples, one by one, and says what each run
did: optimizations to minima and transition states, paths, dynamics, searches, the workflow
to transition states, reaction networks, crossing points, electron transfer, and the
constants of bias potentials. Where MultiOptPy's README has an example, its command line is
used in the form mopt-rs takes it ([migration.md](migration.md), "Command lines of
MultiOptPy's examples"). Every command on this page was run as it is written; where a run
was not taken to its end, that is said.

## Install

From PyPI:

```bash
pip install mopt-py
```

installs the Python package with the compiled Rust core (wheels for Linux and Windows,
CPython 3.12 and later).

From the source, as a local install (in the directory of a clone or of the zip of a release):

```bash
pip install .
```

builds the Rust core with maturin (a Rust toolchain is needed) and installs the package. This
is also the way on macOS, for which no wheel is published: the README gives the steps for a
wheel built there with `maturin build --release`, as an example (macOS was not among the
platforms the release was tested on).

The distribution is called `mopt-py` and is imported as `mopt_rs` (`import mopt_rs`); it comes
with the commands `optmain`, `nebmain`, `ieipmain`, `mdmain`, `confsearch`, `relaxedscan`,
`orientsearch`, `freqmain`, `ircmain`, `edamain`, `etmain`, `run_autots`, `run_automecp`, `run_mapper`,
`run_kinetics`, `run_rcmc`, `run_biasopt`, `run_bde`, `run_descriptors` and `moledit`,
`mopt-py COMMAND ...` for any of them, and `mopt-mcp` (the MCP server).

Engines:

- Built into mopt-rs, nothing else needed: `-os gxtb` (g-xTB 2.0.1, preliminary; H to Lr,
  molecules), `-os gfn2xtb` (GFN2-xTB), `-os gfn1xtb` (GFN1-xTB), `-os gfn0xtb` (GFN0-xTB),
  `-os gfnff` (GFN-FF), the last four for the elements H to Rn; the model potentials `lj`,
  `emt`, `eam`, `meam`, `tersoff`.
- Optional, installed only as needed (none comes with mopt-rs, and each is imported only when
  a calculation uses it): `-xtb GFN2-xTB` (and `GFN1-xTB`) uses the package tblite
  (`pip install "mopt-py[tblite]"`, or `".[tblite]"` from the source), `-pyscf` PySCF
  (`"mopt-py[pyscf]"`), and `-os ase:module:Class` any ASE calculator (`"mopt-py[ase]"`).
  `"mopt-py[qm]"` installs PySCF, tblite, and ASE together. An engine
  whose package is missing says so when
  the run starts, with the command that installs it; `python -m mopt_rs.calculators` lists
  every engine with the version installed or the command to install it.

Without Python, `cargo build --release -p mopt-rs` makes `target/release/mopt`, which runs
the same commands with the built-in engines (`mopt optmain ...`).

## The inputs

`examples/quickstart/` holds the files of `test/` of MultiOptPy 1.21.2 that its README
uses:

| File | What it is |
|---|---|
| `SN2.xyz` | fluoromethane and hydroxide (charge -1, in its second line) |
| `aldol_rxn.xyz` | acetaldehyde and the enol of acetaldehyde |
| `aldol_rxn_PT.xyz` | a guess of a transition state of the aldol system |
| `aldol_rxn/` | 17 structures along a path of the aldol reaction (`_0.xyz` ... `_80.xyz`) |
| `ieip_test/` | HCN and HNC (`hcn_A.xyz`, `hcn_B.xyz`) |
| `s8_for_confomation_search_test.xyz` | an S8 ring |
| `config_autots_run_xtb_test.json` | MultiOptPy's settings of the AutoTS workflow (GFN2-xTB) |
| `config_autots_builtin.json` | the same settings with the built-in GFN1-xTB (made for this page) |

and the inputs made for this page: `model_surfaces/` (surfaces of two variables),
`autots_hcn/` (six two-point methods), `mapper_hcn/`, `mapper_lj7/`, `mapper_c8h10/`,
`mapper_entrance/` and `mapper_states/` (reaction networks), `automecp/` (crossing points),
`etmain/` (electron transfer), and `biasopt_lj7/`, `biasopt_pd/`, `biasopt_descriptors/`,
`model_ligand/` (constants of bias potentials); `README.md` in the directory lists them file by file.

```bash
cd examples/quickstart
```

## The examples

### On a surface of two variables

The model surfaces of two variables (`-os mb2d`, `wolfe_quapp`, `leps`, `leps_ho`,
`six_hump_camel`, `gauss_wells`, ...; [running.md](running.md#plain-variables-no-atoms)) take
a file of named variables in place of a structure, and the commands that optimize, follow a
path, or map a network run on them in a second or less, with stationary points that are known
exactly:

```bash
optmain model_surfaces/mb2d_start.txt -os mb2d -opt rsirfo_bfgs -ns 300
optmain model_surfaces/mb2d_ts_guess.txt -os mb2d -opt rsirfo_bofill -order 1 -fc 1 -ns 300
run_autots model_surfaces/leps_ho_ends.txt -cfg model_surfaces/config_autots_leps_ho.json --run_step4
run_mapper model_surfaces/mb2d_start.txt -cfg model_surfaces/config_mapper_mb2d.json
run_mapper model_surfaces/six_hump_camel_start.txt -cfg model_surfaces/config_mapper_six_hump_camel.json
```

| Run | Time | What it found |
|---|---|---|
| the minimum of the Müller-Brown surface (`mb2d`) from (-0.55, 1.44) | 0.1 s | (-0.5582, 1.4417), value -0.146700: its deepest minimum; 5 gradients |
| the saddle point from (-0.8, 0.6) (`-order 1`, an exact Hessian every step) | 0.1 s | (-0.8218, 0.6245), value -0.040665: its highest saddle point; 3 gradients and 3 Hessians |
| AutoTS between the two minima of LEPS with a harmonic oscillator (`leps_ho`): DS-AFIR, NEB, the saddle point, its IRC | 3.8 s | the saddle point at (2.0208, -0.1729), value -0.875225, 3.63 above the deeper minimum (-4.509176); the IRC ends at both minima |
| `run_mapper` with ADDF on the Müller-Brown surface | 0.3 s | its three minima and two saddle points, every stationary point but the maxima; 3 jobs, 1147 gradients |
| `run_mapper` with ADDF on the six-hump camel function | 0.7 s | its six minima (two at -1.031628, two at -0.215464, two at 2.104250) and seven saddle points; 6 jobs, 2821 gradients |

The values agree with the stationary points of the surfaces as
[running.md](running.md#plain-variables-no-atoms) lists them (found by Newton's method from a
grid, and tested) to the digits shown. A file of variables is one `name value` per line,

```text
x -0.55
y 1.44
```

and the two ends of a path are two frames in one file, each headed by the number of variables
and a comment line, as in `leps_ho_ends.txt`. The AutoTS settings take one candidate
(`top_n_candidates: 1`): the path has one maximum, and further candidates are images that are
no maxima. The functions, their constants and their sources are in
[running.md](running.md#plain-variables-no-atoms).

### A transition state from a guess

```bash
optmain aldol_rxn_PT.xyz -xtb GFN2-xTB -opt rsirfo_block_bofill -order 1 -fc 5
optmain aldol_rxn_PT.xyz -os gfn1xtb -opt rsirfo_block_bofill -order 1 -fc 5
optmain aldol_rxn_PT.xyz -xtb GFN2-xTB -opt rsirfo_block_bofill -order 1 -fc 5 -freq
optmain aldol_rxn_PT.xyz -os gfn1xtb -opt ccqn -freq
optmain aldol_rxn_PT.xyz -os gxtb -opt ccqn -freq
```

The first three are MultiOptPy's command as it is. Converged in 10 iterations with 3 exact
Hessians (GFN2-xTB) and in 13 with 3 (GFN1-xTB). With `-freq` the vibrational analysis follows:
one imaginary frequency (241i cm^-1 with GFN2-xTB), written to `normal_modes.txt` with the
thermochemistry in `thermochemistry.txt`.

The last two need no settings of the search: `-opt ccqn` climbs the lowest mode of the Hessian
(`migration.md`, "CCQN transition-state search"), here from a guess whose Hessian already has a
negative curvature. Converged in 11 iterations with one exact Hessian of the start (GFN1-xTB,
255i cm^-1) and in 15 (the built-in g-xTB, 665i cm^-1).

### A path between structures

```bash
nebmain aldol_rxn -xtb GFN2-xTB -ns 50 -adpred 1 -nd 0.5
nebmain aldol_rxn -os gfn1xtb -ns 50 -adpred 1 -nd 0.5
```

MultiOptPy's command as it is: the 17 structures of the directory, put 0.5 Angstrom apart,
50 iterations. Both runs did their 50 iterations and named two candidates for transition
states (the images at the maxima of the energy profile); neither was relaxed to the
tolerance of mopt-rs by then (largest force 5e-3 and 2e-3 Hartree/Bohr against 3e-4), and
the log says how to go on (`nebmain --restart RUN_DIRECTORY -ns N`). MultiOptPy runs its
iterations without such a test. `-qsmv2` and `-qsm`, which MultiOptPy's settings of the
workflow use, are accepted as well (`reaction_paths.md`, "Reaction path between structures").

### A transition state between two structures (iEIP)

```bash
ieipmain ieip_test -xtb GFN2-xTB
ieipmain ieip_test -os gfn1xtb
```

MultiOptPy's command as it is. Converged after 99 iterations (GFN2-xTB) and 74 (GFN1-xTB);
the estimate is `hcn_A_ts_guess.xyz` in the run directory, and `optmain FILE -order 1`
from it finds the transition state (`-ieip_opt optimize=on` does that by itself).

### Molecular dynamics

```bash
mdmain aldol_rxn_PT.xyz -xtb GFN2-xTB -temp 298 -traj 1 -time 100000
```

MultiOptPy's command as it is: 100000 steps of 0.5 fs with a Nose-Hoover chain at 298 K.
It was started and stopped after five minutes; with `-time 2000` it ran to its end in 3
seconds (2001 gradients), and with `-os gfn1xtb -time 500` in 4 seconds.

### Orientations of two molecules

```bash
orientsearch aldol_rxn.xyz -part 1-4 -ma 95 1 5 50 3 11 -nsample 5 -xtb GFN2-xTB -opt rsirfo_block_fsb -modelhess
```

MultiOptPy's command (`python orientation_search.py ...`) as it is: five random
orientations of atoms 1-4 against the rest, each optimized with the artificial force. All
five converged, to two distinct structures. With `-os gfn1xtb -nsample 2` both samples
converged to one structure.

### Conformers

```bash
confsearch s8_for_confomation_search_test.xyz -xtb GFN2-xTB -ns 2000
confsearch s8_for_confomation_search_test.xyz -os gfn1xtb -ns 2000
```

MultiOptPy's command (`python conformation_search.py ...`) as it is. Finished after 31
candidates with 5 conformers (GFN2-xTB, about a minute) and with 2 (GFN1-xTB, eight
minutes); `conformers.xyz` in the run directory is the ensemble.

### A relaxed scan

MultiOptPy: `relaxed_scan.py SN2.xyz -nsample 8 -scan bond 1,2 1.3,2.6 -elec -1 -spin 0
-xtb GFN2-xTB -opt crsirfo_block_fsb -modelhess`.

```bash
relaxedscan SN2.xyz -nsample 8 -scan bond 1,2 1.3,2.6 -xtb GFN2-xTB -opt crsirfo_block_fsb -modelhess
relaxedscan SN2.xyz -nsample 8 -scan bond 1,2 1.3,2.6 -os gfn1xtb -opt crsirfo_block_fsb -modelhess
```

Eight points of the C-F distance from 1.3 to 2.6 Angstrom, each optimized under the
constraint. The run lists the energies of the points, the minima along the scan, and the
candidates for transition states (`SN2_ts_candidate_1.xyz`). The charge is that of the
line `-1 1` of `SN2.xyz` at every point. With GFN2-xTB the scan names one candidate (the
point at 1.857 Angstrom, 59.8 kcal/mol above the lowest point; 407 gradients); with the
built-in GFN1-xTB the highest point is the first one, the end of the scan at 1.3 Angstrom,
and no candidate is named (216 gradients).

### Hard constraints within their null space (`-constraint_method`)

From 2.5.0 every command with hard constraints (`-fix`, `-pc`, `-gfix`, `-uc`) takes the steps
of its methods with a Hessian within the null space of the constraints, by default: the reduced
Hessian of the Lagrangian without the stiffness across the constraints that the projection adds
(see [optimization](optimization.md), "How the hard constraints are kept"). `-constraint_method
projection` keeps them by projection, as up to 2.4.1. The inputs are in
`constraints_nullspace/`; every command was run with both methods (`-constraint_method
nullspace`, which is what the commands below do without the option, and `-constraint_method
projection`; built-in g-xTB):

```bash
cd constraints_nullspace
optmain ethanol.xyz -os gxtb -pc manual bond 2,3 1.60 -constraint_method nullspace
optmain butane.xyz -os gxtb -pc manual dihedral 1,2,3,4 90 -constraint_method nullspace
optmain ammonia.xyz -os gxtb -pc manual oop 1,2,3,4 15 -constraint_method nullspace
ircmain hcn_ts.xyz -os gxtb -fix 2 -constraint_method nullspace
ircmain hcn_ts.xyz -os gxtb -fix 2 -irc_method gs2 -constraint_method nullspace
freqmain ethanol_fixed.xyz -os gxtb -fix 1,2 -constraint_method nullspace
optmain hno.xyz -os gxtb -mf opt_mesx 0 3 -pc bond 1,2 -constraint_method nullspace
```

| Run | Held | Projection | Null space |
|---|---|---|---|
| ethanol, minimum | C-O at 1.60 Angstrom | 17 iterations, -155.020107894 | the same |
| butane, minimum | C-C-C-C dihedral at 90 degrees | 57 iterations, -158.407152411 | the same |
| ammonia, minimum | out-of-plane angle of one N-H at 15 degrees (`oop` is `-uc oop(c,a,b,d)`) | 7 iterations, -56.543122694 | the same |
| HCN, IRC (LQA) | nitrogen fixed | 99 gradients; ends -93.424252403 and -93.435637471 | the same |
| HCN, IRC (GS2) | nitrogen fixed | 267 gradients; ends -93.424252364 and -93.435637380 | the same |
| ethanol, vibrations | both carbon atoms fixed | 20 vibrations, 233.43, 244.56, 302.12, ... cm^-1 | the same 20 (only the vibrations within the constraints are listed) |
| HNO, singlet-triplet crossing | N-O distance (at the input) | 37 iterations, 76 gradients; the states 5.2e-5 Hartree apart | 8 iterations, 18 gradients; 4e-9 Hartree apart, mean energy -130.454604086 |

Energies in Hartree; every run took at most 1.1 s. Where the steps are those of the projection
in exact arithmetic (RS-I-RFO, LQA, the vibrations) both methods give the same numbers. The
crossing point differs: the null-space method closes the gap between the two states by a Newton
step along the difference gradient within the constraints, the projection by its gap term in
the gradient, which stops at the convergence criteria. (Up to 2.4.1 the projection stopped
after 26 iterations with the states 7.6 mEh apart, which was not a crossing point; see the
changelog.)

The workflows take the method as an option shared by every step, on the command line or in
`shared_settings` of the settings file (`"constraint_method": "nullspace"`; [settings of
`run_mapper`](settings_mapper.md), [of `run_autots`](settings_autots.md)):

```bash
run_autots ieip_test/hcn_A.xyz ieip_test/hcn_B.xyz -cfg autots_hcn/config_gsm.json --run_step4 \
    -pc bond 1,2 -constraint_method nullspace
```

HCN and HNC with the C-N distance held at that of `hcn_A.xyz` (2.4 s): one transition state,
-93.35066256 Hartree with both methods (runs differ by a few 1e-9), whose IRC ends at the two minima
within the constraint; the barriers are 52.9 and 46.2 kcal/mol with both methods. The page
`autots_report.html` names the constraints and the method that kept them. From Python:
`Optimizer(..., fix_atoms=[1], constraint_method="nullspace")` and
`irc_path(..., constraint_method="nullspace")`.

### A minimum under a bias potential (an artificial force, `-ma`)

MultiOptPy: `optmain SN2.xyz -ma 150 1 6 -pyscf -elec -1 -spin 0 -opt rsirfo_block_fsb
-modelhess`.

```bash
optmain SN2.xyz -ma 150 1 6 -pyscf -elec -1 -spin 1 -opt rsirfo_block_fsb -modelhess
optmain SN2.xyz -ma 150 1 6 -xtb GFN2-xTB -opt rsirfo_block_fsb -modelhess
optmain SN2.xyz -ma 150 1 6 -os gfn1xtb -opt rsirfo_block_fsb -modelhess
```

`-ma 150 1 6` pushes atoms 1 and 6 together with 150 kJ/mol; the result is the structure
at the end of the pushed path, and `SN2_traj.xyz` is the path. With PySCF (B3LYP/def2-SVP,
the defaults) the run converged in 126 iterations; with GFN2-xTB in 93 and with the
built-in GFN1-xTB in 62 (charge -1 from the file).

MultiOptPy: `optmain aldol_rxn.xyz -ma 95 1 5 50 3 11 -pyscf -elec 0 -spin 0 -opt
rsirfo_block_fsb -modelhess`.

```bash
optmain aldol_rxn.xyz -ma 95 1 5 50 3 11 -xtb GFN2-xTB -opt rsirfo_block_fsb -modelhess
optmain aldol_rxn.xyz -ma 95 1 5 50 3 11 -os gfn1xtb -opt rsirfo_block_fsb -modelhess
```

Converged in 118 (GFN2-xTB) and 102 (GFN1-xTB) iterations. With `-pyscf -spin 1` in the
place of `-xtb GFN2-xTB` it is MultiOptPy's command; that form was run for `SN2.xyz` only.

### Forces on a dihedral and an out-of-plane angle (`-af`, `extended_pushes`; experimental)

```{warning}
**Experimental.** The artificial forces on other coordinates than distances are an extension
of mopt-rs that is tested but not validated on reactions.
```

`-af` puts a constant force `alpha s` on a coordinate `s` other than a distance: an angle, a
dihedral, the height of a centre over the plane of its three neighbours. Its strength `gamma`
(kJ/mol) is the barrier that the force removes: with `gamma` above the barrier along `s` the
structure goes over it, below it the structure stays in its well
([bias_potentials.md](bias_potentials.md), "Strength, and what `gamma` means"). The files are
in `examples/quickstart/extended_afir/`: `ethane.xyz` (staggered) and `ammonia.xyz`, minima of
the built-in g-xTB (`optmain ethane_start.xyz -os gxtb -tcc`, the same for ammonia).

```bash
cd examples/quickstart/extended_afir
optmain ethane.xyz -os gxtb -af dihedral 3 1 2 6 gamma=24 target=-120
optmain ethane.xyz -os gxtb -af dihedral 3 1 2 6 gamma=6
optmain ammonia.xyz -os gxtb -af oop 1 2,3,4 gamma=48
optmain ammonia.xyz -os gxtb -af oop 1 2,3,4 gamma=12
```

| Force | `gamma` / barrier | Result | Gradients |
|---|---|---|---|
| dihedral H3-C1-C2-H6, `target=-120` | 24 / 14.6 kJ/mol | 180.0 to 60.0 degrees: the next staggered minimum | 35 |
| the same, no target | 6 / 14.6 kJ/mol | 171.0 degrees: turned by 9.0 degrees, in its well (the cosine model gives 8.1) | 16 |
| height of N over the plane of the H atoms | 48 / 26.2 kJ/mol | 0.366 to -0.485 Angstrom: inverted | 12 |
| the same | 12 / 26.2 kJ/mol | 0.320 Angstrom: on its side | 6 |

The barriers are those of g-xTB, from the transition states below; each run took under a
second. Without `target=` a force above the barrier on a dihedral turns it on over the next
wells; the target ends the turn in the well 120 degrees on.

`run_mapper` uses these forces as further tasks of each minimum with `extended_pushes`
([mapper.md](mapper.md)). The settings `config_mapper_extended_gxtb.json` run `afir_ts` with a
window of pairs (0.5 to 0.6 Angstrom) that holds no pair of atoms, so that the extended pushes
are the only tasks; their `gamma` is that of the pairs, 100 kJ/mol (`extended_gamma_kJmol`):

```bash
cd examples/quickstart/extended_afir
run_mapper ammonia.xyz -cfg config_mapper_extended_gxtb.json -map_opt extended_pushes=oop --output_dir map_ammonia
run_mapper ethane.xyz -cfg config_mapper_extended_gxtb.json -map_opt extended_pushes=dihedral --output_dir map_ethane
```

| Run | Transition state (g-xTB) | Imaginary wavenumber | Reference | Evaluations, time |
|---|---|---|---|---|
| ammonia, `extended_pushes=oop` | planar, 26.2 kJ/mol (6.27 kcal/mol) | -998.8 cm-1 | 21.2 kJ/mol (1773 cm-1, the electronic barrier; 24.2 kJ/mol with the zero-point energies) | 97 gradients, 13 Hessians, 0.6 s |
| ethane, `extended_pushes=dihedral` | eclipsed, 14.6 kJ/mol (3.50 kcal/mol) | -338.1 cm-1 | 12.2 kJ/mol (`V3` = 1024 cm-1, experiment, NIST CCCBDB) | 673 gradients, 10 Hessians, 3.0 s |

Each run found the one transition state of its molecule, which leads back to the same
minimum on both sides (the inversion of ammonia, the turn of ethane by 120 degrees). g-xTB puts
both barriers 2 to 5 kJ/mol above the references. These two runs are in
`tests/quickstart_examples.rs`.

### The workflow to transition states (AutoTS)

```bash
run_autots aldol_rxn.xyz -cfg config_autots_run_xtb_test.json
run_autots aldol_rxn.xyz -cfg config_autots_builtin.json
```

MultiOptPy's quick start (`python run_autots.py aldol_rxn.xyz -cfg
config_autots_run_xtb_test.json`) as it is: step 1 pushes the two molecules together
(AFIR), step 2 relaxes the path of step 1 (`nebmain`), step 3 optimizes the highest images
to transition states with a vibrational analysis. `--run_step4` adds the IRC from every
transition state and the optimization of its ends. The work directory (`work_dir` of the
settings) gets `autots_report.html`, a page with the structures, the energy profile, and
the settings that opens in a browser, and `autots_summary.csv`.

What the runs did:

| Settings | Time | Step 3 |
|---|---|---|
| `config_autots_run_xtb_test.json` (GFN2-xTB, `QSMv2`) | 1.5 minutes | of three candidates one converged to a transition state with one imaginary frequency; two did not converge |
| `config_autots_builtin.json` (GFN1-xTB, `QSMv2`) | 10 s | three candidates, all converged with one imaginary frequency: two different transition states (the first two candidates end at the same one) |

A candidate that does not converge is reported as such in the summary and in the report.
With GFN2-xTB and without `QSMv2` in step 2 (the default direction of the chain) the run
ended the same way: the same transition state from the second candidate (-17.526439
Hartree), the other two not converged.

The same workflow can be assembled step by step from the Python API, on `SN2.xyz`
with the built-in GFN1-xTB: see [python_workflows.md](python_workflows.md) and
`examples/python_autots/`.

#### Two structures and six two-point methods (HCN and HNC)

From 2.4.0 a settings file of `run_autots` names the method of step 1 (`step1_method`); with
two structures (two files, or the first and last frames of one) a two-point method joins them.
HCN and HNC with the built-in g-xTB, one settings file per method, with the IRC of step 4:

```bash
run_autots ieip_test/hcn_A.xyz ieip_test/hcn_B.xyz -cfg autots_hcn/config_gsm.json --run_step4
```

| `step1_method` | Time | Result |
|---|---|---|
| `ds_afir` | 1.5 s | one transition state |
| `gsm` | 4.2 s | one transition state |
| `fsm` | 1.3 s | one transition state |
| `ieip` | 1.4 s | one transition state |
| `idpp` | 2.0 s | one transition state |
| `geodesic` | 2.1 s | one transition state |

All six reach the same transition state, -93.353157 Hartree with one imaginary mode near
1050i cm^-1, whose IRC ends at HCN and HNC. With g-xTB HNC lies 7.1 kcal/mol above HCN; the
barrier is 51.8 kcal/mol from HCN and 44.6 kcal/mol from HNC (`autots_summary.csv`). The
times are wall times of the release build in WSL on the development machine (16 threads), as
for every example below that gives a time.

### Reaction networks

`run_mapper` (MultiOptPy: `python run_mapper.py mapper_test.xyz -cfg config_mapper_test.json`)
takes the same settings file. It explores each minimum with the method named in its settings
(pushes between atoms, between molecules and on the cell, `afir_ts`; one-ended growing
strings, `se_gsm`; ADDF; nanoreactor dynamics; ...), finds the transition states and their IRCs,
takes a network to another surface (`-remap`, `-single_points`), maps crossing points of two
states, and solves the kinetics of the network, on isolated systems, ONIOM surfaces, and
periodic cells (fixed or variable); what it does not do on a surface is refused by name. See
[mapper.md](mapper.md).

Two networks that run in seconds with the built-in engines:

```bash
run_mapper mapper_lj7/lj7.xyz -cfg mapper_lj7/config_mapper_lj7.json -map_opt priority=tabu
run_mapper mapper_hcn/hcn_bent.xyz -cfg mapper_hcn/config_mapper_hcn_builtin.json
```

| Run | What it found |
|---|---|
| seven argon atoms (`lj`, `priority=tabu`), 3.0 s: 30 jobs | all four minima of the cluster and 6 transition states; 5605 gradients, 2181 Hessians |
| HCN (`gfn1xtb`), 0.3 s: 2 jobs, every task of the two minima | HCN and HNC (21.2 kcal/mol above HCN) with the transition state between them (58.0 kcal/mol above HCN); 107 gradients, 21 Hessians |

The search runs on the electronic energies (`queue_energy=electronic`, the default): the
queue ranks the minima by them, as up to 2.3.0. The free energies of the minima and transition
states whose vibrations are known (`free_energy_hartree` of `nodes.csv`) are for reading the
results: the kinetics at the end of a run (`kinetics=on`) and the report take them. With
`-map_opt queue_energy=free` the search takes them as well; on these two networks that found
nothing more: the HCN run is the same, the LJ7 run above finds three of the four minima and 4
transition states (5306 gradients, 2.5 s), and with the default priority (`boltzmann`) both
find three minima and 4 transition states, with 4938 gradients on the electronic energies and
5789 on the free ones.

The HCN settings have no `step2_settings`: the paths are not relaxed, and the guesses are the
maxima of the AFIR paths themselves. The input is HCN bent a little (the hydrogen 0.1
Angstrom off the axis). From the exactly linear `ieip_test/hcn_A.xyz` the only push, of the
nitrogen towards the hydrogen, lies on the axis: it compresses the molecule without bending
it, the hydrogen cannot move over to the nitrogen, and the run ends with HCN alone.

Each run directory has `mapper_report.html` (the network, its energy diagram, the species,
and the analyses of the network: transition path theory, metastable sets, maps), `nodes.csv`,
`ts_edges.csv`, and a page per job under `jobs/`.

#### A Claisen rearrangement with a kinetic priority: allyl vinyl ether

```bash
cd examples/quickstart/mapper_claisen
run_mapper allyl_vinyl_ether.xyz -cfg config_mapper_claisen_gxtb.json
```

The built-in g-xTB (`rgxtb`, restricted) explores allyl vinyl ether, CH2=CH-O-CH2-CH=CH2. The
pushes act only between the six heavy atoms (`active_atoms` 1, 4, 5, 7, 10, 12: the carbons and
the oxygen) at 250 kJ/mol, on pairs 2 to 7 Angstrom apart; the paths are relaxed by NEB (step
2), the guesses optimized with five exact Hessians (step 3), and every transition state is
followed by its IRC (step 4). The queue is ranked by kinetics (`use_rcmc`): the populations of
the network after `rcmc_reaction_time_s` = 1e4 s at `rcmc_temperature_K` = 298.15 K, from the
lowest minimum, on the electronic energies; `queue_priority.log` and `queue_populations.json`
record every choice. `temperature_K` = 1000 is the temperature of the free energies of the nodes,
and so of the populations and analyses of the report (see [mapper.md](mapper.md),
"Populations"). Three jobs run at a time, in batches whose result does not depend on the number
of workers; `max_iterations` = 5000 is only a bound: the exploration ends when every task of
every minimum it explored has run.

Measured with mopt-rs 2.4.0 (2.4.1 changes nothing in the exploration), 16 threads: 35 minutes,
420 jobs, 157847 gradients and 6234 exact Hessians.

| Species (`species.csv`) | Conformers (minima) | Lowest, kcal/mol (electronic) |
|---|---|---|
| S1, 4-pentenal `C(=O)CCC=C` | 24 | 0.0 |
| S2, allyl vinyl ether `O(C=C)CC=C` | 18 | 20.2 |

The network has 42 minima and 105 transition states. Four transition states join the two
species (`species_ts.csv`); the lowest, TS10 of the [3,3] shift, is
32.8 kcal/mol above the lowest conformer of allyl vinyl ether, and the rearrangement releases
20.2 kcal/mol (electronic energies of g-xTB). The other transition states turn the conformers of
each species into each other.

#### Minima joined pair by pair: C8H10

With two or more inputs a two-point method joins them (`method=gsm`, `ds_afir`, ...;
[mapper.md](mapper.md#between-minima-ds_afir-gsm-fsm-ieip-idpp-geodesic)), and every minimum
found on the way is paired with the known ones and queued in its turn:

```bash
run_mapper mapper_c8h10/cyclooctatriene.xyz mapper_c8h10/bicyclooctadiene.xyz \
    -cfg mapper_c8h10/config_mapper_c8h10_gxtb.json
```

Cycloocta-1,3,5-triene and cis-bicyclo[4.2.0]octa-2,4-diene, minima of the built-in g-xTB
with the same numbering of the atoms (the bicyclic diene 2.7 kcal/mol lower), joined by the
growing string. The 6 jobs (`max_iterations`) gave 11 minima, 8 transition states and one
dissociation channel in 5.6 minutes (3 threads of a machine with other work; 11991 gradients,
225 Hessians):

| Transition state | Between | Height |
|---|---|---|
| the 6π electrocyclic closure (disrotatory), TS6 | the triene and the bicyclic diene | 29.3 kcal/mol above the triene |
| the turn of the four-membered ring, TS4 | the two mirror images of the bicyclic diene | 0.9 kcal/mol above the diene |
| turns about single bonds, TS1 and TS2 | conformers of octa-1,3,5,7-tetraene | 5.4 and 6.9 kcal/mol above the lowest of them |

and four paths 76 to 126 kcal/mol above the bicyclic diene: to a diradical, to
5-vinylcyclohexa-1,3-diene (which lies 1.3 kcal/mol above the diene), from there to octatetraene,
and the loss of H2. The IRC of the last ends at TS4: by symmetry it runs down the ridge between the
two mirror images, and the log says that it may bifurcate there. With a method that goes from
minimum to minimum the network depends on what is found first; the runs of earlier versions, whose
chains started differently, found other high-lying species beside the same closure.
The minima of the inputs were made for this example: the triene from its SMILES, the diene
from its SMILES with the hydrogens numbered to match the triene, each minimized with g-xTB and
checked by its Hessian.

#### An entrance channel: NH3 + HCHO

```bash
run_mapper mapper_entrance/nh3_hcho.xyz -cfg mapper_entrance/config_mapper_entrance_gxtb.json
```

`entrance_structures=30` makes 30 structures of the two molecules, turned and placed in
contact at random (seeded), as further inputs. With g-xTB all 31 inputs were minimized to one
complex, 3.4 kcal/mol below the separated molecules (`DC0`, joined to the complex without a
barrier), and the 20 jobs (4.6 minutes, 3 threads of a machine with other work) found three
rearrangements of the complex below 1 kcal/mol, and one at 3.2 kcal/mol where the molecules are
nearly apart (its imaginary mode has 0.6 cm-1).
No addition to aminomethanol came up: it needs the C-N bond and the shift of a hydrogen from
N to O together, which pushes of one pair of atoms did not give within 20 jobs (nor with a
push of 250 kJ/mol). The settings minimize the inputs with tight criteria and mode kill
(`step4_settings`), since the complex is flat.

#### Inputs from SMILES

`run_mapper -smiles "N.C=O" -cfg config.json` builds the structure from SMILES (3D and UFF)
and maps from it like an input file; see [mapper.md](mapper.md#inputs-from-smiles--smiles).

#### Two spin states in one network: N2O and HNO

With `states` (`"0,1;0,3"`: the singlet and the triplet) the network holds the minima of both
states, and the pushes between them end at their crossing points (MECP) as well as at
transition states ([mapper.md](mapper.md)):

```bash
run_mapper mapper_states/n2o_bent.xyz -cfg mapper_states/config_mapper_n2o_crossings_gxtb.json
run_mapper mapper_states/hno.xyz -cfg mapper_states/config_mapper_hno_states_gxtb.json
```

**N2O** (built-in g-xTB, crossing points only: `ts_states: none`; pushes and pulls,
`include_negative_gamma`), 11.4 s, 6 jobs:

| Node | State | kcal/mol above N2O | Structure |
|---|---|---|---|
| EQ0 | singlet | 0 | linear N2O, N-N 1.109, N-O 1.169 Angstrom |
| EQ1 | triplet | 83.8 | bent, 120 degrees |
| EQ2 | triplet | 54.0 | N2 + O(3P) apart (N-O 4.96 Angstrom) |
| MECP0 | singlet/triplet | 90.7 | bent (109 degrees, N-N 1.264, N-O 1.258 Angstrom), between EQ0 and EQ1 |
| MECP1 | singlet/triplet | 80.0 | N-N 1.095, N-O 1.704 Angstrom, 138 degrees, between EQ0 and EQ2 |

MECP1 is the crossing of the spin-forbidden way to N2 + O(3P), found by a pull of the oxygen
away from the nitrogen: at multireference level it lies about 58 kcal/mol above N2O, near
linear with N-O 1.72 Angstrom (D. R. Yarkony and co-workers, J. Chem. Phys. 1993; the abstract,
OSTI 5903934). Its N-O distance is close to that of the reference; its energy is not: g-xTB
puts the crossing 22 kcal/mol higher. This is an example of the workflow, not of the accuracy
of g-xTB for N2O. The triplet of N2O needs the
second-order SCF (`"calc_option": ["scf=second_order"]` of `step1_settings`): with the default
mixer its SCF ends on an internal instability.

**HNO** (built-in g-xTB, transition states and crossing points), 4.1 s, 8 jobs, against the
coupled-cluster values of U. Bozkaya, J. M. Turney, Y. Yamaguchi, H. F. Schaefer III
(J. Chem. Phys. 2012, DOI 10.1063/1.4704895; the values of the abstract):

| Node | kcal/mol above singlet HNO | Bozkaya et al. |
|---|---|---|
| triplet HNO | 19.3 | 18.45 |
| triplet NOH | 28.9 | 26.18 |
| singlet NOH | 39.9 | 42.23 |
| TS triplet HNO - triplet NOH | 62.2 | 57.76 |
| TS singlet HNO - singlet NOH | 81.7 | |
| MECP singlet/triplet HNO | 25.6 | |
| MECP singlet/triplet NOH | 48.2 | |

Both crossing points are minima on the seam (`seam_check` of `crossing_edges.csv`).

**The packing of four benzene molecules in a cell that changes** (GFN-FF; `variable_cell` in
`step1_settings`, the pushes act between whole molecules and on the cell):

```bash
run_mapper mapper_benzene_crystal/benzene_crystal.xyz \
    -cfg mapper_benzene_crystal/config_mapper_benzene_gfnff.json
```

4 jobs, 2541 gradients, 185 Hessians, 20 minutes on a machine with other work:

| Node | kcal/mol per cell | Cell |
|---|---|---|
| input | not a minimum | 7.43 x 9.46 x 6.81 Angstrom, 1.08 g/cm3 |
| EQ0 | 0.00 | 7.42 x 7.43 x 7.42 Angstrom, 1.27 g/cm3 |
| EQ1 | 0.01 | 7.42 x 7.42 x 7.43 Angstrom, 1.27 g/cm3 |
| TS0, EQ0 - EQ1 | 1.51 | |
| TS1, EQ0 - EQ0 | 0.20 | |

The orthorhombic input has the packing of the crystal; GFN-FF draws it into a nearly cubic and denser
one. This is an example of the workflow, not of the accuracy of GFN-FF for the crystal. The variables
include the cell: the job that ends at "0 imaginary modes" (job 1) is reported and leaves no
transition state.

**Water and carbon monoxide on MgO** (built-in g-xTB): the first steps of the water-gas shift on a
cluster of the (100) surface, Mg9O9 in two layers. The lower layer is held fixed (`fix_atoms` in
`shared_settings`), the pushes act among the atoms of the two molecules, and the transition states
of fast steps are left out (`ts_searches: unless_fast`, at 500 K):

```bash
run_mapper mapper_mgo_wgs/mgo_co_h2o.xyz \
    -cfg mapper_mgo_wgs/config_mapper_mgo_gxtb.json
```

30 jobs, 18698 gradients, 1223 Hessians, 74 minutes (8 threads of a machine with other work):
17 minima and 14 transition states. The main ones, in kcal/mol from water and CO, both adsorbed on
magnesium atoms (EQ0; Mg-O 2.10, Mg-C 2.24 Angstrom):

| Node | kcal/mol | Structure |
|---|---|---|
| EQ1 | -2.5 | CO on an oxygen atom of the edge (CO2 with two electrons of the oxide, C-O 1.40 and 1.22 Angstrom), water on Mg |
| TS2, EQ2 - EQ5 | 12.5 | a proton goes from the water to that species |
| EQ5 | 12.2 | COOH and OH on the surface |
| TS4, EQ7 - EQ6 | 8.1 | a hydrogen atom of the water goes to the carbon atom, 1452i cm-1; 10.4 above EQ7 |
| EQ6 | -35.8 | formate and hydroxide on the surface |
| EQ12, EQ13 | -37.1 | formate with an oxygen atom of the water, the hydroxyl with one of the oxide |
| TS10, EQ13 - EQ12 | -16.9 | the formate goes from one magnesium atom to another, 20.1 above both |

Formate on the surface is the intermediate discussed for this reaction on MgO (T. Shido,
K. Asakura, Y. Iwasawa, J. Catal. 1990, 122, 55, doi:10.1016/0021-9517(90)90261-h). Its
decomposition to CO2 and H2 is not among the steps found. This is an example of the workflow: the
oxygen and magnesium atoms of so small a cluster lie at edges and corners and react more
readily than those of the flat surface. For a surface in a periodic cell, and what it costs, see
"g-xTB in periodic cells" in `docs/source/calculators.md`.

### Crossing points of two states (`run_automecp`)

```bash
run_automecp automecp/methylene.xyz -cfg automecp/config_automecp_pyscf.json \
    -ma 150 2 3 -state2 0 3
```

Methylene on its singlet and triplet surfaces with PySCF (HF/STO-3G): the artificial force
closes the H-C-H angle (`-ma 150 2 3`), the second state is the triplet (`-state2 0 3`). The
search took 3.7 s and found one minimum-energy crossing point, at -38.3359639654 Hartree,
22.8 kcal/mol above the minimum of the singlet and 62.9 kcal/mol above that of the triplet,
a minimum on the seam; `automecp_summary.csv` and `automecp_report.html` are in the work
directory. (With the built-in GFN1-xTB the two surfaces of methylene do not cross along this
push, so the example uses PySCF.) These numbers are of 2.3.0, which minimized the input first;
from 2.4.0 the pushes start from the input as it is given.

Triplet oxygen with ethylene and with benzene, built-in g-xTB (the input files say `0 3`, the
first state; `state2` of the settings is the singlet):

```bash
run_automecp automecp/o2_ethylene.xyz -cfg automecp/config_automecp_o2_ethylene_gxtb.json
run_automecp automecp/o2_benzene.xyz -cfg automecp/config_automecp_o2_benzene_gxtb.json
```

| Run | Push | Time | Crossing points (MECP) |
|---|---|---|---|
| O2 + ethylene | both carbons towards both oxygens, 150 kJ/mol | 26 s | one, 13.1 kcal/mol above the minimum of the triplet its meta-IRC reaches (62.4 above that of the singlet), a minimum on the seam |
| O2 + benzene | one carbon towards one oxygen, 150 kJ/mol | 42 s | one, 49.9 kcal/mol above the minimum of the triplet and 21.4 above that of the singlet, a minimum on the seam |

The meta-IRC ends are minimized with tight criteria and mode kill (`step3_settings`), since
the complexes of O2 are flat. The atoms of `o2_ethylene.xyz` are moved by about 0.001 Angstrom from the
symmetric arrangement: a search that starts symmetric stays so, and from the symmetric one it ended at a
saddle point on the seam or did not converge.

### Why a barrier is high: distortion and interaction (`edamain`, `-eda`)

```bash
optmain eda/water_dimer.xyz -os gxtb -eda auto
optmain eda/diels_alder_ts_guess.xyz -os gxtb -order 1 -fc 5 -freq \
    -eda 1-4,7-12 5,6,13-16 -eda_dist 1,6 4,5
ircmain 20*/eda/diels_alder_ts_guess_OPT_*/diels_alder_ts_guess_optimized.xyz -os gxtb -fc 5 \
    -eda 1-4,7-12 5,6,13-16 -eda_dist 1,6 4,5
```

| kcal/mol | water dimer (minimum) | butadiene + ethylene (transition state) |
|---|---|---|
| relative to the relaxed fragments | -4.72 | 21.76 |
| distortion | 0.15 | 26.54 (butadiene 16.84, ethylene 9.70) |
| interaction | -4.87 | -4.79 |
| - electrostatic | -2.64 | 2.76 |
| - exchange-repulsion | 2.97 | 43.68 |
| - orbital | -4.46 | -45.80 |
| - dispersion | -0.74 | -5.43 |

The barrier of the Diels-Alder reaction is the price of bending the two molecules: at the
transition state (forming bonds 2.20 Angstrom) the attraction of the orbitals has just caught up
with the repulsion. `ircmain -eda` draws the same parts along the whole path
([energy_decomposition.md](energy_decomposition.md)). `edamain FILE` analyses a structure or a
path as it is.

### Electron transfer (`etmain`)

```bash
etmain etmain/pentadiene_anion.xyz -os gfn1xtb -elec -1 -spin 2 \
    -et_donor 1,2,6-8 -et_acceptor 4,5,11-13 -et_lambda_s 0.6 0.6
etmain etmain/ethylene_dimer_3.5.xyz -os gfn1xtb -et_method hopping -et_carrier hole \
    -et_donor 1,4-8 -et_acceptor 2,3,9-12
etmain etmain/ferrocene_pair.xyz -os gfn1xtb -et_method hopping -et_carrier hole \
    -et_donor 1-21 -et_acceptor 22-42
etmain etmain/vanadium_hexaaqua_pair.xyz -os gfn1xtb -elec 6 -spin 5 \
    -et_method hopping -et_carrier electron -et_charges 3 3 -et_mult 3 4 3 4 \
    -et_donor 1-19 -et_acceptor 20-38
```

| System | Method | Time | Result |
|---|---|---|---|
| 1,4-pentadiene radical anion: the electron between the two vinyl groups across the CH2 bridge | EDEEL (A. Mutsuji, K. Saita, S. Maeda, RSC Adv. 2023, 13, 32097; within one molecule of donor, bridge, and acceptor: chapter 4 of A. Mutsuji, PhD thesis, Hokkaido University, 2025), solvent reorganization 0.6 eV | 4.0 s | 11 crossings along the solvent coordinate; Marcus-Levich-Jortner rate `log10 k = 9.4` |
| ethylene dimer at 3.5 Angstrom (HAB11: A. Kubas et al., J. Chem. Phys. 2014, 140, 104105), a hole | hopping: the transfer integral of the projection method, the four-point reorganization energy, Marcus | 0.5 s | `J` 252 meV (`J_eff` 119 meV; the HAB11 reference is 519 meV, see the note on GFN couplings in [electron_transfer.md](electron_transfer.md)), reorganization energy 0.34 eV, 1.5e13 1/s |
| two ferrocene molecules on one axis, Fe-Fe 6.8 Angstrom, a hole (ferrocene / ferrocenium self-exchange) | hopping | 1.8 s | `J` -0.5 meV, reorganization energy 0.026 eV, 6.0e9 1/s |
| two hexaaquavanadium complexes, V-V 6.5 Angstrom, an electron (`[V(H2O)6]3+/2+` self-exchange, one of the couples of the EDEEL paper): the pair as given is two V(III) complexes (charge 6, quintet); `-et_charges 3 3` are the charges without the electron, `-et_mult 3 4 3 4` the multiplicities of each complex without and with it | hopping | 4.0 s | `J` 2.1 meV, reorganization energy 0.087 eV, 5.8e10 1/s |

The runs above are transfers within one molecule and hops at the distance of the input. The
self-exchange of two separate molecules in a solvent, with the crossing of the two states and a
bimolecular rate constant, is "Between two separate molecules" of
[electron_transfer.md](electron_transfer.md); `examples/electron_transfer` builds and runs the 13
complexes of the EDEEL paper and six other couples. `-et_charges A B` takes its two values since 2.2.0 (up to
2.1.1 only the default, two neutral molecules, could be used).

```{warning}
The two pairs of metal complexes show that such a pair runs (charges, multiplicities, the
four optimizations, the coupling). Their numbers are not those of the reactions:

- **The reorganization energy is far too small with GFN1-xTB.** The four optimized
  structures of the vanadium run have V-O 2.130 Angstrom in the V(III) complex and
  2.151 Angstrom in the V(II) complex, a difference of 0.021 Angstrom; the measured distances
  differ by about 0.13 Angstrom (1.99 and 2.12 Angstrom, as tabulated for the hexaaqua
  ions). The inner reorganization energy grows with the square of that difference, so
  0.087 eV is low by more than an order of magnitude. GFN1-xTB has no spin polarization (the
  multiplicity only sets the occupations) and does not contract the 3+ ion. Ferrocene and
  ferrocenium come out 0.021 Angstrom apart in Fe-C (2.065 and 2.085 Angstrom).
- **There is no solvent.** The outer reorganization energy, the larger part in water, is not
  in a gas-phase run (`-et_lambda_s` adds one that is given).
- **The rate is that of a hop at the fixed distance of the input** (1/s). A measured
  self-exchange rate constant is bimolecular (1/(M s)); it also has the work of bringing two
  cations together and their encounter equilibrium, so the two cannot be set side by side.

For numbers that mean something, run the same command with a density functional through
PySCF (the EDEEL paper used UwB97X-D with def2-SV(P) and def2-TZVP) and give the outer
reorganization energy.
```

### A molecule from SMILES to its bond energies (`moledit`, `freqmain`, `run_bde`, `run_descriptors`)

One molecule taken through the commands that build, edit, analyse and describe it:

```bash
moledit smiles "CCO" -o ethanol.xyz
moledit smiles "Oc1ccccc1" -o phenol.xyz
moledit edit replace ethanol.xyz --target 9 --fragment methyl -o methoxyethane.xyz
moledit relax phenol.xyz
moledit descriptors phenol.xyz
optmain ethanol.xyz -os gxtb
freqmain 20*/ethanol_OPT_*/ethanol_optimized.xyz -os gxtb -temp 298.15 -press 101325
run_bde ethanol.xyz -os gxtb
run_descriptors phenol.xyz -os gxtb -desc geometry electronic
```

(`freqmain` takes the optimized structure from the dated run directory of `optmain`.)

| Command | Time | What it did |
|---|---|---|
| `moledit smiles` | under 0.1 s | ethanol and phenol in 3D from their SMILES, relaxed with UFF (ethanol 1.07 kcal/mol) |
| `moledit edit replace` | under 0.1 s | the hydrogen of the hydroxyl group (atom 9) replaced by a methyl group: methoxyethane, 12 atoms, the oxygen bonded to two carbons |
| `moledit relax` | 0.1 s | phenol relaxed with UFF in 8 steps (`phenol_uff.xyz`) |
| `moledit descriptors` | under 0.1 s | the descriptors of the page (Crippen logP, rotatable bonds, volume 91.4 and solvent-accessible surface 259.6 Angstrom^2, ...) in `phenol_descriptors.json` |
| `optmain` (g-xTB) | 0.2 s | the minimum of ethanol in 17 gradients |
| `freqmain` | 0.1 s | one analytic Hessian: Cs, no imaginary mode (the lowest 256 cm^-1), zero-point energy 0.0808 Hartree, the thermochemistry at 298.15 K and 1 atm |
| `run_bde` | 4.8 s | the eight bonds of ethanol as five lines (the equivalent C-H bonds of each carbon together), dH at 298.15 K below |
| `run_descriptors` | 0.1 s | the geometric and electronic descriptors of phenol from g-xTB (three energies: the molecule, its cation and its anion), and the ones not defined for it named with the reason |

The bond dissociation enthalpies of ethanol from `run_bde` (kcal/mol, 298.15 K) against
experiment (the table of bond energies of LibreTexts, T3; the C-O value from the older table
on the same page):

| Bond | g-xTB | Experiment |
|---|---|---|
| CH3CH2O-H | 105.5 | 104.7 |
| CH3-CH2OH | 88.1 | |
| C2H5-OH | 98.3 | 94 |
| H-CH(OH)CH3 | 95.1 | |
| H-CH2CH2OH | 101.6 | |

The fragments are optimized and analysed as the molecule is, each in the spin of lowest energy
(`-fragment_spin ground`, the default; here all of them doublets); a radical whose optimization
ends at a saddle point (here the three radicals CH2OH, CH2CH2OH and CH3CH2O, cut from the
planar conformation of the input) is displaced along its imaginary mode and optimized again,
and the notes of the run say so ([bde.md](bde.md)); every species of this run ends at a
minimum.

### The constants of bias potentials as parameters (`run_biasopt`)

See [bias_optimization.md](bias_optimization.md) for the command.

**A kinetic objective: the argon cluster with two pair potentials (`biasopt_lj7/`).** Three
minima of the seven-atom cluster (`eq0`, the pentagonal bipyramid, `eq1`, `eq3`) and the
three transition states between them, from the network of `mapper_lj7/`, with the built-in
`lj`. Two Lennard-Jones pair potentials are added, `-rp {e13} 3.8 1 3 value {e25} 3.8 2 5
value`: atoms 1 and 3 touch in `eq3` only, atoms 2 and 5 in `eq1` and `eq3`, so the two well
depths (kJ/mol) move the isomers against each other. The kinetic network of the six
stationary points is solved at 30 K for 1 ns from `eq0`.

```bash
cd biasopt_lj7
run_biasopt settings.json --stage learn      # 3 species from their reference energies
run_biasopt settings.json --stage optimize   # the ratio of two populations
run_biasopt settings.json --stage match      # the nearest species
run_biasopt settings.json                    # the three in one run (8 s)
run_biasopt settings_rcmc.json --stage optimize
run_biasopt settings_free_energy.json --stage optimize   # the same ratio in free energies
```

| Stage | What it did |
|---|---|
| `optimize` (`settings.json`, the exact solver `expm`) | objective `(ln(pop_eq3 / pop_eq1) - ln(3))^2`: from `e13 = e25 = 0.2` (ratio 0.42) to `e13 = 0.728`, `e25 = 0.205` (ratio 3.00) in 10 evaluations of the model, 3.6 s; the gradient of the populations is `dp/dE` of the kinetics times `dE/dp` of the stationary points, both exact |
| `optimize` (`settings_rcmc.json`, the solver `rcmc`) | objective `(ln(pop_eq3 / pop_eq0) - ln(0.5))^2`: `e13 = 0.580`, `e25 = 0.488` in 8 evaluations, 3.6 s. With `rcmc` a state that is contracted at the time (`eq1` here) has no population of its own, so the objective uses the two that remain |
| `optimize` (`settings_free_energy.json`, `"free_energy": true`) | the objective of `settings.json` with the Gibbs free energies at 30 K in the kinetic network: `e13 = 0.807`, `e25 = 0.209` (ratio 3.00) in 12 evaluations, 3 s; see below |
| `learn` | three species whose targets are the energies of `eq1` and `eq3` above `eq0` (kcal/mol). The targets were made with the model itself at `(e13, e25)` = (0.3, 0.3), (0.6, 0.5), (0.8, 0.2), so the fit has a known answer: it returns them to 1e-4 in 4 to 6 evaluations each |
| `match` | the optimized parameters (0.728, 0.205) against that table, Euclidean distance with the ranges as scales: `species_c` (0.8, 0.2) at 0.15, then `species_a` at 0.91 and `species_b` at 1.02 |

The species of this example are synthetic (their reference values come from the model), which
shows that the three stages work and nothing about chemistry; for real species see the note
on what a fitted parameter means in [bias_optimization.md](bias_optimization.md).

**The same objective in free energies (`settings_free_energy.json`).** It differs from
`settings.json` by `"free_energy": true` and `-temp 30` in `optmain`. Every stationary point
then gets the thermochemistry of `optmain -freq` (rigid rotor, harmonic oscillators with the
quasi-RRHO treatment of `-freq_corr`, Grimme's by default, at `-temp` and `-press`), its
Gibbs free energy is the quantity `G_<name>`, and the kinetic network takes the free energies
in place of the energies. `-temp` is the temperature of the free energies and
`kinetics.temperature` that of the rates; they are not tied to each other, so set both. At
the start (`e13 = e25 = 0.2`), relative to `eq0` in kcal/mol:

| | `eq1` | `eq3` | `ts01` | `ts03` | `ts13` |
|---|---|---|---|---|---|
| `E` | +0.094 | +0.145 | +0.250 | +0.265 | +0.226 |
| `G` at 30 K | -0.061 | -0.005 | +0.117 | +0.143 | +0.078 |

In free energy the two other minima lie below the bipyramid, mostly by its rotational
symmetry number (D5h, 10; `kT ln 10` is 0.14 kcal/mol at 30 K). At the result `eq3` is
favoured less against `eq1` in `G` than in `E` (by 0.02 kcal/mol, 0.3 `kT`), so the same
ratio of 3 needs a deeper well `e13` (0.807 instead of 0.728).

The symmetry number comes from the point group of the structure within `-symm_tol`, and that
changes on the way: `eq0` is D5h (10) at the start and C2v (2) once `e13` has distorted it
(at the third evaluation, `e13` = 0.55). Taken anew, `G_eq0` would drop there by `kT ln 5`
(0.10 kcal/mol), a step that no derivative sees. `run_biasopt` keeps the symmetry number,
the rotor, and the number of vibrations of every stationary point from its first evaluation,
so `G_eq0` has no step, and the run says once, in the log and in `biasopt_trials.csv`, that
`eq0` now has another point group. This objective would not feel the step anyway: `eq1`
and `eq3` are in equilibrium with each other through `ts13` within 1 ns, so their ratio
depends on `G_eq3 - G_eq1` alone. `pop_eq0` does: 0.085 at the result with the symmetry
number 10 of the start, 0.482 with `-nosymm` added to `optmain` (every structure C1,
symmetry number 1), at the same parameters.

The derivative of a free energy takes in the third derivatives of the surface along the
response of the structure where the calculator has them analytically
(`"free_energy_third_derivatives"`, by default `"auto"`; derivation 5 of
[bias_optimization.md](bias_optimization.md)); `lj` has them, so the run above has them.
With `false` they are left out: at the start that gives `dG_eq0/de13` = -4.09e-5 Hartree per
unit of `e13` instead of -3.29e-5 (central differences of `G` at the stationary points
converged further than `-tcc`: -3.29e-5), and the run ends at `e13 = 0.807`, `e25 = 0.211`,
also in 12 evaluations. Both ends meet the objective: one condition on two parameters holds
along a curve, and the two gradients lead to different points of it.

**A barrier as the objective: a virtual ligand on palladium (`biasopt_pd/`).** The oxidative
addition of allyl bromide to Pd(0) with one ligand, and its reverse, the reductive
elimination from the allyl complex, with g-xTB (`-os gxtb_rs`: the package `gxtb-rs-python`;
`pip install gxtb-rs-python`). The ligand is BiCl3 as a virtual ligand (the sources are in
[bias_optimization.md](bias_optimization.md)): its electronic effect is set by the
equilibrium length `r` of a harmonic restraint on the three Bi-Cl bonds (one parameter for
the three, force constant 2.0 a.u., fixed; a longer Bi-Cl bond makes the ligand more
electron-withdrawing), its steric effect by the scale `w` of a Lennard-Jones potential
between the Cl atoms and the substrate:

```
"bias": ["-kp", "{k}", "{r}", "2,3", "{k}", "{r}", "2,4", "{k}", "{r}", "2,5",
         "-rp", "{w}", "1.0", "3-5", "6-14", "scale"]
```

The three stationary points (`pi_complex.xyz`, `ts.xyz`, `allyl_complex.xyz`) were found
with mopt-rs itself: the product (eta3-allyl)Pd(Br)(BiCl3) was built and optimized, the
path came from `run_autots` started at the product with an artificial force that pushes C
and Br together (from the pi complex, forces that push Pd onto the C-Br bond did not cross
the barrier), and the highest image was optimized to the transition state (Pd-C 2.44,
Pd-Br 2.49, C-Br 2.30 Angstrom, one imaginary frequency). Without a bias the transition
state is 2.7 kcal/mol above the pi complex and 25.0 kcal/mol above the allyl complex.

```bash
cd biasopt_pd
run_biasopt settings.json --stage evaluate   # the model and its derivatives (2 minutes)
run_biasopt settings.json --stage optimize   # the barrier of the reductive elimination
```

| Stage | What it did |
|---|---|
| `evaluate` | at `r = 2.40`, `w = 1.0`: barrier of the reductive elimination `E_ts - E_allyl` 25.4 kcal/mol; its exact derivatives are -11.9 kcal/mol per Angstrom of `r` (a longer Bi-Cl bond, a more electron-withdrawing ligand, lowers it) and +0.3 kcal/mol per unit of `w`; 138 s (279 gradients, 8 Hessians) |
| `optimize`, objective `(E_ts - E_allyl)/kcalmol` | the barrier went from 25.36 to 23.21 kcal/mol at `r = 2.60`, `w = 0.21` in 30 evaluations (27 minutes), and the run ended at its number of evaluations, not converged. 20 of the 30 evaluations were refused: beyond `r` of about 2.6 Angstrom the optimization of the allyl complex ends in another minimum (BiCl3 leaves the metal for the bromide), which is not the complex of the model. The result is therefore the edge of the range in which this model holds, not a minimum inside the range of `r` (2.25 to 2.75) |

`biasopt_report.html` shows the run while it goes on; `biasopt_trials.csv` has every refused
evaluation with its reason.

**Parameters of real ligands (`learn`): the method, under verification.** `settings.json`
also has a `training` section for BiF3, BiCl3, and BiBr3: for each, the barrier of the
reductive elimination and the energy of the pi complex above the allyl complex, computed
for the real complex with g-xTB and no bias (BiF3 26.15 and 23.23, BiCl3 24.98 and 22.29,
BiBr3 26.31 and 23.68 kcal/mol; the transition states have one imaginary frequency each).
`run_biasopt settings.json --stage learn` fits `r` and `w` of the virtual ligand to each
ligand and writes `species_parameters.csv` and `species_fit.csv`, and `--stage match` ranks
them. This is how parameters of real ligands are determined; the results of this example
are still being verified and are not given here. Note that for these three ligands the
real complexes were computed anyway, so the fit is a check of what the two-parameter model
can reproduce, not a saving; and that the differences between the three ligands are about
1 kcal/mol, at the edge of what such a fit can resolve.

**A model ligand and a recommendation (`model_ligand/`, experimental).** The oxidative addition of
chlorobenzene to Pd(PR3) with model substituents of the built-in g-xTB, whose parameters for 13
phosphines are built in ([model_ligands.md](model_ligands.md)):

```bash
cd model_ligand
run_biasopt learn.json --stage learn -o ligands        # the parameters of PMe3 and PF3
run_biasopt settings.json --stage optimize -o result   # the parameters of the lowest barrier
run_biasopt settings.json --stage match -o result      # which of the 13 has the lowest barrier
```

| Stage | What it did (3 threads) |
|---|---|
| `learn` | the parameters of both ligands (`ligands/species_parameters.csv`), those of the built-in table; 24 s |
| `optimize` | the barrier went from 14.0 to 9.0 kcal/mol in 60 evaluations (207 s). It ended at its number of evaluations with changes below 1e-4 kcal/mol, held by the edge of the domain of the 13 ligands |
| `match` | P(cyclopentyl)3 first with 10.7 +- 1.9 kcal/mol, then PEt3 (12.0) and PPh3 (12.3); four ligands are left out as their expected error is above 2.5 kcal/mol; 144 s |

`result/biasopt_report.html` has the course of the parameters and the recommendation.

**Differentiable descriptors as the handle and the target (`biasopt_descriptors/`).** The
functions of [`-ubias`](bias_potentials.md) include the geometric and steric descriptors of the
[catalogue](descriptor_catalogue.md), with exact gradients and Hessians, and a measure of
`run_biasopt` is any such expression of an optimized structure, so one descriptor can be the
bias and another the objective. Two models with the built-in g-xTB, each from its minimum (built
with `moledit smiles` and optimized with `optmain -os gxtb -tcc`):

- `settings_chair.json`: the bias `k*(cp_theta([1-6]) - 90*deg)^2` pulls the Cremer-Pople angle
  `theta` of cyclohexane from the chair (180 degrees) towards the twist-boat (90); the measures
  are `theta` (`cp_theta([1-6])/deg`) and the amplitude `Q`; the objective `(theta - 160)^2`
  asks for the force constant `k` that holds the ring 20 degrees from the chair.
- `settings_benzene.json`: a force `a` on the alternation of the bonds,
  `a*(dist(1,2) + dist(3,4) + dist(5,6) - dist(2,3) - dist(4,5) - dist(6,1))`; the measures
  are HOMA, the bond length alternation and the planarity; the objective
  `(aromaticity - 0.8)^2` asks for the force that brings HOMA to 0.8. (A measure cannot be
  named `homa`: the names of the quantities are variables of the objective, and `homa` is a
  function of the grammar.)

```bash
cd biasopt_descriptors
run_biasopt settings_chair.json --stage evaluate     # theta, Q and their derivatives in k
run_biasopt settings_chair.json --stage optimize     # the k that puts theta at 160 degrees
run_biasopt settings_benzene.json --stage optimize   # the force that brings HOMA to 0.8
```

| Model | Stage | What it did (16 threads) |
|---|---|---|
| chair | `evaluate`, `k = 0.002` | `theta` 175.70 degrees, `Q` 0.5738 Angstrom; the exact `d theta / dk` is -2071 degrees per unit of `k` (central differences of optimizations at `k` +- 5e-5: -2071.3); 0.8 s |
| chair | `optimize` | `k = 0.00996`: `theta` 160.0000 degrees, `Q` 0.5648 Angstrom, after 14 evaluations (51 gradients and 51 Hessians of g-xTB); 7.6 s |
| benzene | `evaluate`, `a = 0.001` | HOMA 0.99697, `d HOMA / da` -2.29 per Hartree/Bohr; 0.3 s |
| benzene | `optimize` | `a = 0.0131` Hartree/Bohr: HOMA 0.80000 with a bond length alternation of -0.0557 Angstrom, the ring still planar; 12 evaluations (9 accepted); 3.2 s |

The derivative of a measure is that of the exact stationary point (`grad m . dx*/dk`). An
optimization that stops early along a soft mode leaves the measure off it: with `-tcc` alone
(BFGS updates) `Q` of the chair came out 1.7e-4 Angstrom off, and its central differences over
`k` differed from the exact derivative by up to 13 %; with an exact Hessian at every step
(`-fc 1`, as in these settings; cheap for molecules of this size) the change of `Q` from
`k = 0.001` to `0.003` and the integral of its exact derivative agree to 1e-4 (`theta` to
1e-5). Give `-fc 1` (or a short interval) when a measure depends on soft motions. The chair
itself sits at `theta = 180`, where `theta` is not differentiable: its derivative there is
finite and zero across the kink, and the leftover asymmetry of the optimized chair (179.9995
degrees) is enough for the bias to act.

## Examples to come

These are not in `examples/` yet; they are written down as the next examples to build from the
commands above.

### Interactions that send a mixture into one phase (kinetic design)

A Lennard-Jones mixture of two or three kinds of atoms (a periodic cell or a large cluster, with
its own `epsilon` and `sigma` for every pair of kinds, as in the Kob-Andersen mixture) has many
minima that belong to different phases: crystals of one packing or another (fcc, hcp, bcc, an
ordered alloy), a mixture that has come apart into two phases, an amorphous solid. The question is
which pair parameters make one phase the one the system reaches in a given time at a given
temperature, not only the lowest one.

1. `run_mapper` explores the network of the mixture for a set of pair parameters.
2. Every minimum is put into a phase by order parameters of the structure (a classification of
   the local environments such as common-neighbour analysis, `Q6`, the composition of the
   neighbours for a demixing), so that the populations of the phases are what is compared.
3. `run_kinetics` gives the populations at the time and the temperature of interest; the
   population of the phase wanted is the score of the parameters. The report of `run_mapper`
   ("Kinetics of chosen paths") shows the same for the paths into that phase against the others.
4. Over the parameters: a coarse grid first, with the network explored again at every point
   (the minima and transition states change with `epsilon` and `sigma`); then `run_biasopt` with
   the pair parameters as its parameters and the population of the phase as its objective, near a
   point of the grid, where the stationary points stay the same ones.

How the pair parameters are reached today: the built-in `lj` takes its parameters from the
elements (UFF values of He to Rn, combined), so a mixture of Ne, Ar, Kr and Xe is at hand but its
pairs cannot be tuned. A tunable pair term is an expression of `-ubias` on top of it, with its
constants as named parameters (`eps_ab`, `sig_ab`), which `run_biasopt` takes as its parameters;
`lj` with its own `epsilon` and `sigma` for every pair of elements (a `-calc_opt` of the
calculator) is still to be added for the grid of step 4.

What is to be watched: the network grows quickly with the size of the system, so the phases have
to be few and well told apart and the cell small; the populations of the solver `rcmc` change in
steps with the parameters (its reference times), so the optimization uses `propagate` or `expm`
and RCMC is for reading the result; and a population is a kinetic score only for the time chosen,
so the time is part of the question.

## Where to go from here

- [running.md](running.md): how a run is set up and what it leaves (settings files,
  interruption and restart), with links to the pages of the calculators, the optimizations,
  the paths, the dynamics, and the searches; each with the measurements behind its defaults.
- [cli_reference.md](cli_reference.md): every option of every command, and which of
  MultiOptPy's options are not implemented yet.
- [migration.md](migration.md): where mopt-rs differs from MultiOptPy and why, by topic.
