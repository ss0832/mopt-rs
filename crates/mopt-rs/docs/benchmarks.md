# Benchmarks

## Data sets

The optimizer benchmarks below use sets made for mopt-rs, not a standard benchmark set of the
literature (such as Baker's set of transition states): the numbers are comparisons between methods
and versions on the same starts, and they cannot be compared with published counts. Apart from the
structures of MultiOptPy's test set, the sets were built in the development sessions; where their
scripts or structures are not in the repository, this table says so.

| set | sections | what it is | starts | in the repository |
|---|---|---|---|---|
| MultiOptPy's test set, GFN2-xTB (48 starts) | "RS-I-RFO against MultiOptPy", "Pairs of the block updates" | 16 cases on the structures of MultiOptPy 1.21.2 `test/`: minimizations, AFIR, and the saddle point of the aldol reaction with exact Hessians every 1, 3, 5 or 10 iterations or a model Hessian (table below; tblite, the same options for both programs) | the given structure and two copies displaced at random (Gaussian, 0.03 Angstrom per coordinate, seeds 1 and 2) | the script (`tools/bench/compare_mop.py`); the structures are MultiOptPy's (some of them in `examples/quickstart`) |
| MultiOptPy's test set, built-in g-xTB (34 runs) | "Steps taken back", "Pairs of the block updates" | 17 cases of the same structures (`-os rgxtb`, `-ns 1000`): minimizations and AFIR with and without `-modelhess`, the aldol saddle point with `-fc 1`, `5`, `10` or `-modelhess` | the given structure and one copy displaced at random (Gaussian, 0.03 Angstrom, seed 1007) | no (session script) |
| Co hydroformylation, minimizations (8) | "Steps taken back", "Pairs of the block updates" | frames of a `run_mapper` exploration of HCo(CO)3 + propene + CO + H2 (21 atoms, g-xTB): frames 150 and 199 of the AFIR path PP000009, 275 of PP000011, 160 of PP000014, 210 of PP000000, 250 of PP000001, 85 of the IRC of TS000006 and 60 of that of TS000001; most of them with H2 or CO apart from the complex | the frames as they are (`-modelhess fischerd3old`, `-ns 300`) | no (frames of the developer's own run) |
| Co hydroformylation, saddle searches (21) | "Steps taken back", "Pairs of the block updates" | the highest frames of the seven IRCs of the same run | each displaced at random three times (Gaussian, 0.06 Angstrom per coordinate, seeds 3, 103, 203) | no |
| Twelve reactions, g-xTB (24 guesses) | "Pairs of the block updates" | epoxidation, Claisen rearrangement, Diels-Alder, hydroboration, hydroformylation, intramolecular aldol, reductive elimination, Swern oxidation, Wittig, [2+2+2] cyclization, SN2, aldol, from the structures of MultiOptPy's test set, each pushed by AFIR (`rsirfo_fsb -modelhess -ns 500`, the pushes of MultiOptPy's examples) | frames 1 and 4 of each AFIR path, that is just after the start of the push (see the note in that section); searches with exact Hessians every 5 or 10 iterations or at the start only | no (session script) |
| Epoxidation, GFN0-xTB (20 starts) | "Pairs of the block updates" | the transition state of ethylene and peroxyacetic acid: the five built guesses of `crates/mopt-rs/examples/bench_ts_updates.rs` (shifted by 0.2 Angstrom, turned by 30 and 90 degrees, rattled by 0.05 Angstrom, farther and turned) | each guess and three copies displaced at random (Gaussian, 0.04 Angstrom, seeds 1001 to 1003); exact Hessians at the start only, every 20 or every 10 iterations. Found: converged, one imaginary mode, and the three forming and breaking bonds within the ranges of the example | the guesses (the example); the displacements no |
| Periodic cells (20 cases, 10 of them with `-vc`) | "Pairs of the block updates" | vacancies, adatom hops, exchanges, interstitials and a bond rotation (list in that section) with EAM, MEAM, EMT and Tersoff, built with ASE (`bulk`, `fcc100`, `fcc111`, `graphene`, ...); the two ends relaxed with the same potential (`rsirfo_fsb -fc 10 -ns 300`) | three points of the straight line between the relaxed ends (0.35, 0.5 and 0.65, nearest images), the atoms within 4 Angstrom of the atom that moves most displaced at random (Gaussian, 0.05 Angstrom) | no (session scripts) |
| LJ7 exploration | "Costs of `:sella`" | `run_mapper` on a Lennard-Jones cluster of seven atoms, 30 jobs, `-map_opt priority=tabu` | the run itself | no |
| CCQN, three reactions | "CCQN saddle-region step" | SN2, Diels-Alder and Claisen of MultiOptPy's test set with GFN2-xTB, a reference transition state found from an AFIR path | `TS + alpha (reactant - TS)`, `alpha` = 0.1, 0.3, 0.5 | the script (`tools/bench/ccqn_xtb.py`) |

The timing sections further down name the structures they were measured on.

## RS-I-RFO against MultiOptPy 1.21.2 (GFN2-xTB)

Tool: `tools/bench/compare_mop.py`. Both programs run in the same Python (3.12, NumPy 2.2.6,
SciPy 1.13.1, tblite 0.4.0, the versions MultiOptPy pins), with the same structure, the same
calculator (`-xtb GFN2-xTB`, tblite) and the same options of `optmain`, in Cartesian
coordinates, one thread each; MultiOptPy is the unmodified 1.21.2 source. The iteration counts
of the long runs change by tens of percent with the rounding of a single step, so every case is
run from the given structure and from two structures displaced at random (Gaussian, 0.03
Angstrom per coordinate, seeds 1 and 2: `--replicas 3`); a case below is the sum over its three
starts. MultiOptPy's own spread is as large: `aldol_min` 20, 19 and 519 iterations from the
three starts.

| case | structure (`examples/quickstart`, MultiOptPy `test/`) | options |
|---|---|---|
| `aldol_min` | `aldol_rxn.xyz` | `-opt rsirfo_block_fsb` |
| `aldol_ts` | `aldol_rxn_PT.xyz` | `-opt rsirfo_block_bofill -order 1 -fc 5` |
| `aldol_ts_fc1`, `_fc3`, `_fc10` | `aldol_rxn_PT.xyz` | the same with `-fc 1`, `3`, `10` |
| `aldol_ts_modelhess` | `aldol_rxn_PT.xyz` | `-opt rsirfo_block_bofill -order 1 -modelhess` |
| `s8_min` | `s8_for_confomation_search_test.xyz` | `-opt rsirfo_block_fsb` |
| `claisen_min` | `claisen_rearrengment.xyz` | `-opt rsirfo_block_fsb` |
| `sn2_afir` | `SN2.xyz` | `-elec -1 -spin 1 -ma 150 1 6 -opt rsirfo_block_fsb` |
| `sn2_afir_modelhess` | `SN2.xyz` | the same with `-modelhess` |
| `aldol_afir` | `aldol_rxn.xyz` | `-ma 95 1 5 50 3 11 -opt rsirfo_block_fsb` |
| `aldol_afir_modelhess` | `aldol_rxn.xyz` | the same with `-modelhess` |
| `diels_alder_min` | `diels_alder_rxn.xyz` | `-opt rsirfo_block_fsb` |
| `diels_alder_min_modelhess` | `diels_alder_rxn.xyz` | the same with `-modelhess` |
| `intramolecular_aldol_min` | `intramolecular_aldol_rxn.xyz` | `-opt rsirfo_block_fsb` |
| `witting_min` | `witting_rxn.xyz` | `-opt rsirfo_block_fsb` |

`hcn_min` (`ieip_test/hcn_A.xyz`) is left out of the sums: MultiOptPy does not converge it in
1000 iterations (mopt-rs: 5).

### What differs from MultiOptPy, and what each difference is worth

Each difference was switched to MultiOptPy's behaviour on its own in a build of the working
tree and run on all 48 starts (iterations in all; MultiOptPy 5234; mopt-rs 2.1.1 5419, worse
than MultiOptPy on 27 starts, geometric mean of the ratio to MultiOptPy 1.088):

| MultiOptPy's behaviour | iterations | starts worse | geo. mean | kept in mopt-rs |
|---|---|---|---|---|
| RFO step of `alpha = 1` scaled to the outer radius (its restricted-step search does nothing), its outer radius not held at 0.1 Bohr in saddle searches, and its predicted energy change with the wrong sign | 5741 | 26 | 1.094 | restricted step |
| the same with the correct prediction | 6031 | 22 | 1.095 | |
| and pairs with `s . y <= 0` skipped in saddle searches | 6106 | 23 | 1.129 | learned |
| the kept Hessian not projected (`-update_proj off`) | 5747 | 30 | 1.169 | projected |

The scaled step was better on the aldol transition state with exact Hessians and worse on the
minimizations (`diels_alder_min` 1175 against 980, `sn2_afir` 501 against 412).

### Trust radius: candidates

The same 48 starts (MultiOptPy 5234):

| candidate | iterations | starts worse | geo. mean |
|---|---|---|---|
| mopt-rs 2.1.1 (MultiOptPy's rule, restricted step, outer cap) | 5419 | 27 | 1.088 |
| Sella's rule, length of the step | 5223 | 24 | 1.029 |
| Sella's rule, largest atomic displacement (0.1 Angstrom at the start) | 5748 | 21 | 1.032 |
| Sella's rule, length of the step, at most 1 Bohr | as without the bound (it was never reached) | | |
| RS-P-RFO (`rsprfo_`) in place of RS-I-RFO | 9695, 2 not converged | 32 | 1.650 |

On the 15 starts of the aldol transition state (MultiOptPy 245 iterations, 2.1.1 273):

| candidate | iterations | gradients | starts worse |
|---|---|---|---|
| Sella's rule, length of the step | 249 | 249 | 8 |
| Sella's rule, largest atomic displacement | 283 | 283 | 4 |
| the same, without `-modelhess` (`-fc 1`, `3`, `5`, `10`; MultiOptPy 115) | 107 | 107 | |
| largest atomic displacement and `:davidson` | 144 | 204 | 3 |
| length of the step and `:davidson` | 192 | 292 | 8 |
| `:davidson` with the rule of 2.1.1 | 192 | 292 | 8 |
| TS-BFGS (`rsirfo_ts_bfgs`) with the rule of 2.1.1 | 2546, 2 not converged | | 6 |
| TS-BFGS, Sella's rule, length of the step | 1693, 1 not converged | | 5 |

`:davidson` here takes its finite differences with `eta = 1e-3` Bohr. With `1e-4` (Sella's
value, in Angstrom) the products were dominated by the noise of the gradients: residuals of
0.1 against curvatures of 0.02, and 246 iterations and 386 gradients instead of 192 and 292.
The refinement only acts without an exact Hessian at the start (`-modelhess`): there the
largest atomic displacement with `:davidson` took 10, 11 and 16 iterations and 30, 31 and 36
gradients against MultiOptPy's 32, 27 and 71.

Kept as the option `:sella`: Sella's rule, with the length of the step in minimizations and
the largest atomic displacement in saddle-point searches. It is not the default: see "Costs of
`:sella`" below.

### Result

Iterations (sums over three starts) of MultiOptPy 1.21.2, of mopt-rs with its default rule
(that of 2.1.1, step for step) and with `:sella`, each with the kept Hessian projected
(`-update_proj on`, the default) and not (`off`). In the last columns the refinement of the
lowest modes (`:davidson`, iterations / gradients) and the Gaussian-process step
(`_gpr_step`), both on top of `:sella`.

| case | MultiOptPy | default | default `off` | `:sella` | `:sella` `off` | `:sella:davidson` | `:sella` `_gpr_step` |
|---|---|---|---|---|---|---|---|
| `aldol_ts` | 31 | 41 | 42 | 25 | 29 | 25 | 25 |
| `aldol_ts_fc1` | 26 | 33 | 33 | 21 | 21 | 21 | 21 |
| `aldol_ts_fc3` | 26 | 32 | 32 | 22 | 22 | 22 | 22 |
| `aldol_ts_fc10` | 32 | 46 | 47 | 39 | 43 | 39 | 39 |
| `aldol_ts_modelhess` | 130 | 121 | 218 | 189 | 215 | 37 / 97 | 189 |
| `aldol_min` | 558 | 334 | 524 | 516 | 615 | 516 | 56 |
| `s8_min` | 137 | 95 | 136 | 123 | 138 | 123 | 103 |
| `claisen_min` | 277 | 281 | 249 | 291 | 302 | 291 | 243 |
| `sn2_afir` | 320 | 412 | 472 | 445 | 445 | 445 | 591 |
| `sn2_afir_modelhess` | 352 | 462 | 450 | 407 | 511 | 407 | 381 |
| `aldol_afir` | 370 | 388 | 396 | 375 | 373 | 375 | 405 |
| `aldol_afir_modelhess` | 404 | 335 | 375 | 248 | 343 | 248 | 193, 1 failed (SCF) |
| `diels_alder_min` | 738 | 980 | 659 | 897 | 778 | 897 | 1646 |
| `diels_alder_min_modelhess` | 320 | 399 | 394 | 381 | 353 | 381 | 532 |
| `intramolecular_aldol_min` | 641 | 780 | 935 | 570 | 725 | 570 | 423 |
| `witting_min` | 872 | 680 | 785 | 721 | 757 | 721 | 750 |
| all 48 starts | 5234 | 5419 | 5747 | 5270 | 5670 | 5118 / 5178 | 5619 |
| starts worse than MultiOptPy | | 27 | 30 | 20 | 24 | 19 | 20 |
| geometric mean of the ratio to MultiOptPy | 1 | 1.088 | 1.169 | 0.987 | 1.064 | 0.916 | 0.914 |
| cases (sums) worse than MultiOptPy | | 11 | 10 | 8 | 11 | 7 | 7 |

`hcn_min`: MultiOptPy does not converge in 1000 iterations; mopt-rs with either rule, with
and without the projection: 5.

Read with the spread of the starts in mind: a single case moves by tens of percent between
starts, and only the sums over all 48 starts and the counts of starts carry weight.

- With `:sella` mopt-rs needs 0.7 % more iterations than MultiOptPy in all (geometric mean of
  the ratio 0.987), with the default 3.5 % more (1.088). The transition state with exact
  Hessians gains most (`-fc 1`, `3`, `5`: 68 iterations against MultiOptPy's 83 and the
  default's 106).
- The projection of the kept Hessian (`-update_proj`) saves iterations with either rule: 5270
  against 5670 (`:sella`) and 5419 against 5747 (default).
- `:davidson` acts only where the search starts without an exact Hessian (`-modelhess`); there
  it took 10, 11 and 16 iterations and 30, 31 and 36 gradients from the three starts, against
  146, 27 and 16 without it (MultiOptPy 32, 27, 71). It wins on the sum and loses on two of
  the three starts in gradients, so it is an option, not a default. With 10 gradients at most
  per refinement: 23, 35 and 24 gradients.
- The Gaussian-process step (`_gpr_step`, with the quadratic model of the base method as its
  prior mean, 2.2.0; see migration_optimizers.md; measured with `:sella`) lowers the geometric mean (0.914) and wins
  large on `aldol_min` (56 against 516), but loses on `diels_alder_min` (1646 against 897),
  `sn2_afir` (591 against 445) and `diels_alder_min_modelhess` (532 against 381), and one start
  stopped on an SCF failure at a structure its step led to. It is not a default. Its version of
  2.1.1 (prior mean at the highest energy) converged none of the 33 minimizations in 1000
  iterations with the default trust radius and took 14145 iterations with `:sella`.

Gaussian-process step on chignolin (138 atoms, `-ns 400`, GFN2-xTB, one thread, `:sella`; neither run converged in 400 iterations): 1.18 s per iteration without it, 1.01 s with
it (the cost of the model does not show next to the spread of the SCF time); energy after 400
iterations -239.5377 Eh without, -239.5452 Eh with. The version of 2.1.1 (default trust rule) took 1.64 s per
iteration against 1.13 s (its minimizations of the model ran to the edge of the ball) and
ended 123 mEh higher.

### Costs of `:sella`

With `:sella` as the default, seven tests of other workflows failed; the default rule of 2.1.1
was therefore kept. What was found by switching the parts of `:sella` one at a time (the step
length instead of the largest atomic displacement in saddle searches, `norm`; the outer trust
radius of the default kept, `cap`):

LJ7 exploration of `run_mapper` (Lennard-Jones, `-map_opt priority=tabu`, 30 jobs; every
RS-I-RFO of the run under the rule named):

| rule | minima | transition states | gradients | exact Hessians | AFIR paths: frames, median step, largest step (Angstrom) | iterations per TS search |
|---|---|---|---|---|---|---|
| default | 4 | 5 | 6424 | 2104 | 24.1, 0.066, 0.265 | 44.9 |
| `:sella` | 3 | 3 | 4967 | 756 | 18.4, 0.110, 0.402 | 12.6 |
| `:sella`, `norm` | 5 | 7 | 5819 | 1330 | 20.5, 0.091, 0.463 | 17.8 |
| `:sella`, `cap` | 5 | 7 | 7308 | 2671 | 22.9, 0.080, 0.265 | 47.8 |
| `:sella`, `norm` and `cap` | 5 | 7 | 7562 | 2691 | 22.9, 0.092, 0.265 | |

The NEB of the AFIR paths handed about as many transition-state estimates to the searches under
every rule (36 to 40), and every search converged. The coarser AFIR paths of `:sella` are not
what loses the transition states (`norm` has paths as coarse and finds 7): it is the searches
themselves. With the largest atomic displacement of 0.1 Angstrom and no outer cap, their first
steps are long for a cluster of soft Lennard-Jones atoms (0.1 Angstrom per atom, the step of all
atoms together much longer than the 0.1 Bohr of the default), and 22 of the 36 searches ended
on the same lowest transition state and 2 on minima (energies -0.00602 and -0.00589 Hartree),
against 16 and none with the default.

`confsearch -tsconf` from the chair transition state of the ethyl Cope rearrangement (GFN0-xTB,
`cli_confsearch::conformers_of_a_transition_state`): with `:sella` the optimization of the input
did not converge to a saddle point and the run stopped; with `norm` or `cap` it passed, as with
the default.

Ozone, conical intersection of two excited states (`-mf opt_meci`, GFN0-xTB sTDA,
`cli_freqmain`): with every variant of `:sella` the search did not converge, and no seam analysis
was written.

Searches on the gradient projection of two states (`variable_cell_states`, crossings and
conical intersections in a fixed periodic cell) did not converge in 400 iterations with any
variant of `:sella` (`:sella`, `norm`, `cap`), and converge with the default. There the energy
whose change is compared with the prediction is not the function whose gradient the step
follows; the default rule shrinks the radius below a ratio of 0.25 and the outer trust radius
judges the steps by the merit function of the projection (`-projection_trust`), while Sella's
rule keeps the radius unless the ratio is off by a factor of 100 (minima).

`cli_mapper_states` (two of its tests) fails with every rule, also with the optimizer of the
working tree replaced by that of 2.1.1: not a consequence of the trust rule.

The variants on the 48 starts of the table above (MultiOptPy 5234):

| rule | iterations | starts worse than MultiOptPy | geo. mean | `-fc 1`, `3`, `5` | `aldol_ts_modelhess` |
|---|---|---|---|---|---|
| default | 5419 | 27 | 1.088 | 106 | 121 |
| `:sella` | 5270 | 20 | 0.987 | 68 | 189 |
| `:sella`, `cap` | 4949 | 28 | 1.029 | 97 | 78 |
| `:sella`, `norm` and `cap` | 5000 | 26 | 1.042 | 100 | 134 |

No variant passes the searches on the gradient projection, so none is the default; `cap` keeps
the gain in the sum and on the LJ7 exploration, not on the transition states with exact
Hessians. A variant that would be expected to pass every test is `cap` with the default rule on
surfaces of two states (where every `:sella` variant failed and the default passes); it was not
built or measured.

## Steps taken back, and several molecules (2.2.1)

What [optimization.md](optimization.md) describes under "Steps that are taken back" and
"Structures of several molecules", measured one at a time and together with the built-in g-xTB
(`-os rgxtb`): `:noreject:fixedframe` is 2.2.0. A rise is the largest of the energy from one
iteration to the next.

Minimizations (`rsirfo_block_fsb`, `-modelhess fischerd3old`, `-ns 300`) from eight structures of
a `run_mapper` exploration of HCo(CO)3 + propene + CO + H2 (21 atoms), most of them with H2 or CO
apart from the complex:

| | iterations | not converged | largest rise (kcal/mol) |
|---|---|---|---|
| 2.2.0 | 1726 | 1 | 127.6 |
| steps taken back alone | 1337 | 1 | 0.6 |
| molecular frames alone | 810 | 1 | 92.7 |
| both (the default of 2.2.1) | 742 | 0 | 0.6 |
| `:sella`, 2.2.0 | 1038 | 0 | 82.9 |
| `-coord auto`, 2.2.0 | 1151 | 0 | 108.3 |
| `-coord auto`, steps taken back | 918 | 1 | 0.6 |

Searches for saddle points (`rsirfo_block_bofill -order 1 -fc 5 -tr 0.2 -mintr 0.1 -tcc -ns 200`)
from the highest points of the seven IRCs of that run, displaced at random (0.06 Angstrom per
coordinate, three starts each):

| | iterations | not converged |
|---|---|---|
| 2.2.0 | 3039 | 10 of 21 |
| steps taken back alone | 3039 | 10 of 21 |
| molecular frames alone, and both | 1823 | 3 of 21 |

Of the three that are left two are at a saddle point whose negative curvature is 1e-5
Hartree/Bohr^2: the forces are a fiftieth of their thresholds, and the displacement (a step along
that mode) is not met. No step of these searches was taken back.

MultiOptPy's test structures (the cases of the first section with the built-in g-xTB; minimizations,
AFIR, and saddle points of the aldol reaction, each with and without a model Hessian or with exact
Hessians, from two starts, 34 runs, `-ns 1000`):

| | iterations | not converged | largest rise (kcal/mol) |
|---|---|---|---|
| 2.2.0 | 6940 | 1 | 94.2 |
| steps taken back alone | 7908 | 1 | 9.6 |
| molecular frames alone | 5942 | 0 | 94.3 |
| both (the default of 2.2.1) | 6092 | 0 | 7.8 |
| `-coord auto`, 2.2.0 | 8828 | 4 | 84.8 |
| `-coord auto`, steps taken back | 8429 | 5 | 7.9 |

(The rise of an AFIR path without its bias is in these numbers.) Single molecules take the steps
of 2.2.0 until one is taken back. A step that is taken back costs its evaluation, which is where
the first option alone takes more iterations.

What became slower: the saddle point of the aldol reaction with a model Hessian and no exact one
(`-modelhess -order 1`), 3702 iterations against 2038 from eight starts. The search ends at a
flat saddle point of two hydrogen-bonded molecules and wanders there within 0.1 kcal/mol. With
exact Hessians (`-fc 5`) the same eight starts take 782 iterations against 2301. `:fixedframe`
gives the searches of 2.2.0.

## Pairs of the block updates of RS-I-RFO (measured for 2.2.2)

MultiOptPy's `block_*` updates are single-pair updates in effect (the history is emptied after every
update; [migration_optimizers.md](migration_optimizers.md)); mopt-rs imposes the latest 4 pairs of a
window of 8 together (independence 0.1). Below, "one pair" is `rsirfo_fsb` / `rsirfo_bofill` (or
`:pairs1`), "4 pairs" the default `rsirfo_block_fsb` / `rsirfo_block_bofill`, `pairs2`, `pairs3`
those numbers of pairs, `i5` `:independence0.5`, `i3` 0.3; all with the steps taken back and the
molecular frames of 2.2.1. A saddle search is found when it converged with exactly one imaginary
mode. From 2.2.2 one pair is the default of the optimizers (`:pairs4` is 2.2.1).

The 48 starts of MultiOptPy's test set with GFN2-xTB (as in "RS-I-RFO against MultiOptPy" above,
`tools/bench/compare_mop.py --replicas 3`, one thread):

| iterations | MultiOptPy 1.21.2 | 4 pairs (2.2.1) | one pair |
|---|---|---|---|
| total of 48 | 5234 | 5398 | 4205 |
| geometric mean ratio to MultiOptPy | 1 | 1.076 | 0.903 |
| AFIR (12 starts) | 1446 | 1591 | 1090 |
| minimizations (21 starts) | 3543 | 3489 | 2900 |
| saddle searches (15 starts) | 245 | 318 | 215 |
| largest rise without AFIR (kcal/mol) | 0.5 | 0.6 | 0.5 |

The energy jumps of 2.2.0 (up to 58 kcal/mol) came from the four pairs: one pair without the steps
taken back and the frames rose by 28.8 at most (4795 iterations). With g-xTB (`-os rgxtb`): the eight
minimizations of the Co complexes above 513 iterations against 742; the 21 saddle searches from the
tops of their IRCs 1186 against 1823 (none unconverged against 3); a set of 34 minimizations 4362
against 6092 (none unconverged).

Saddle searches from two frames of the AFIR path of each of twelve reactions of MultiOptPy's test
set (g-xTB; exact Hessians every 5 or 10 iterations, or at the start only), 24 searches per column,
found / iterations of all. The script meant to take three frames around the highest point of the
path, but it looked for that point in the energy with the bias, which is highest where the push
starts: the guesses are frames 1 and 4, just after the start, for every reaction. (Without the bias,
the highest point of six of the paths is their start as well; for the other six it lies 10 to 105
frames later.) The searches are therefore long ones from near the reactants; the four forms of the
update had the same starts, which is what the table compares.

| | `-fc 5` | `-fc 10` | at the start only |
|---|---|---|---|
| one pair | 19 / 2686 | 18 / 2791 | 18 / 5107 |
| `pairs2` | 18 / 3129 | 17 / 3400 | 12 / 5999 |
| `pairs2`, `i5` | 18 / 2889 | 18 / 3135 | 13 / 5806 |
| 4 pairs | 18 / 3056 | 17 / 3913 | 9 / 5471 |

Of the reactions only the epoxidation found more with four pairs (1 of 6 against 0), and the
Diels-Alder reaction, the hydroboration, the [2+2+2] cyclization and the aldol reaction one or two
more; the others found as many or more with one pair. Where both found the transition state they
found the same one in 34 of 42 searches (`pairs2`), 28 of 36 (4 pairs). The epoxidation with
GFN0-xTB (20 starts, the three intervals; found of 60): one pair 51, `pairs2` 49, 4 pairs with `i5`
47, `pairs3` 46, 4 pairs with `i3` 46, `pairs2` with `i5` 45, 4 pairs 44.

Periodic cells (`bench8` of the session; EAM, MEAM, EMT, Tersoff; 20 cases: vacancies in Cu, W, Mg,
Al and Si, a Ni solute and a Cu dumbbell interstitial, adatom hops on Al(111), Cu(100), Pt(111),
O on Cu(100), H on Pd(111), exchange on Al(100) and Pt(100), a vacancy in Cu(111), H in Pd, N2
splitting on Cu(111), the Stone-Wales rotation in graphene, and the concerted exchange in Si),
three guesses on the straight line between the relaxed ends with a displacement of 0.05 Angstrom
of the atoms near the moving one, the three intervals: 180 searches per row, and with the cell
moving (`-vc`, the ten bulk cases, 90 per row):

| | found, fixed cell | iterations where all found (148) | found, `-vc` | iterations where all found (55) |
|---|---|---|---|---|
| one pair | 154 | 4073 | 64 | 1622 |
| `pairs2` | 155 | 4463 | 61 | 1958 |
| `pairs2`, `i5` | 157 | 4456 | 62 | 1966 |
| 4 pairs | 152 | 4732 | 57 | 1858 |

In fixed cells the four forms found the same transition state in 143 to 146 of the about 150
searches that both forms of a pair found; one pair took the fewest iterations in both settings.

## CCQN saddle-region step: RS-P-RFO vs RS-I-RFO (GFN2-xTB)

Script: `tools/bench/ccqn_xtb.py` (mopt-rs driven from Python, GFN2-xTB through tblite,
finite-difference Hessians for `-fc`). Protocol of Wu and Wang (J. Chem. Theory Comput. 2025, 21, 9054):
for each reaction a reference transition state (TS) is located (AFIR path from the reactant,
highest point refined with RS-I-RFO and exact Hessians), and CCQN starts from
`TS + alpha (reactant - TS)` with `alpha` = 0.1, 0.3, 0.5, using the reactive bonds as the axis
(`cos(phi) = 0.1`, steps 0.1-0.2 Angstrom). Reactions and reactive atoms are from MultiOptPy's
test set: SN2 (OH- + CH3F), Diels-Alder (butadiene + methyl acrylate), Claisen rearrangement.
Each saddle-step method was combined with three Hessian updates (TS-BFGS, block Bofill, block
FSB), with and without an exact Hessian every 5 steps; 27 runs per method and Hessian setting.

A run counts as the reference TS when it converges to a first-order saddle point (one negative
Hessian eigenvalue after removing rigid-body modes) within 0.2 kcal/mol of the reference energy.

| | RS-P-RFO | RS-I-RFO |
|---|---|---|
| `-fc 5`: first-order saddle points | 20/27 | 15/27 |
| `-fc 5`: reference TS | 10/27 | 6/27 |
| updates only: reference TS | 7/27 | 5/27 |
| mean iterations of successful runs (`-fc 5`) | 19 | 16 |

Observations:

- RS-P-RFO reaches first-order saddle points and the reference TS more often; the difference is
  largest for SN2 (`-fc 5`: 6/9 vs 2/9), whose surface is flat around the ion-dipole complex; the
  RS-I-RFO failures there drift away from the reactants.
- Among the updates, TS-BFGS and block Bofill perform alike; block FSB finds no first-order saddle
  point without exact Hessians.
- The Claisen reference TS (34.5 kcal/mol above the reactant) is a high-lying saddle point from the
  AFIR path: all methods mostly converge to saddle points 16.2 and 31.3 kcal/mol lower, so the
  Claisen counts do not discriminate between the methods.

Decision: CCQN keeps RS-P-RFO with TS-BFGS as the default (`-opt ccqn`); RS-I-RFO remains
available as `ccqn_rsirfo`, and any update can be named (`ccqn_block_bofill`, ...). The sample
is small; the comparison will be repeated with the quantum-chemistry calculators.

On Muller-Brown (96 starting points per setting) both saddle-step methods reach the same success
rates; RS-P-RFO needs as many or fewer steps.

## Build profile of the tests

`cargo test` builds with the `test` profile, which inherits `dev`. Without per-package
settings faer and rayon ran unoptimized in tests. Three settings were measured from a clean
target directory with 4 build jobs: the build of `gfn1_xtb`, `cli_optmain` and
`golden_optimizers` (with the library and all dependencies), the summed memory of all build
processes at its peak, and the wall time of each test:

| Setting | Build (s) | Peak memory (GB) | `gfn1_xtb` (s) | `cli_optmain` (s) | `golden_optimizers` (s) | Total (s) |
|---|---|---|---|---|---|---|
| A: everything at opt-level 0 | 85 | 3.7 | 317 | 18.6 | 0.29 | 421 |
| B: dependencies at opt-level 3 | 119 | 3.3 | 222 | 16.6 | 0.25 | 358 |
| C: B and the workspace crates at opt-level 1 | 231 | 4.1 | 33 | 0.77 | 0.10 | 265 |

Decision: C (`[profile.dev.package."*"] opt-level = 3` and `opt-level = 1` in
`[profile.test]`). The three tests pass with the same assertions in all three settings;
opt-level changes no floating-point semantics (Rust has no fast-math), so the results are
those of the unoptimized build. `cargo build` and `cargo clippy` keep opt-level 0 for the
workspace crates. Other builds ran at the same time, so the times are indicative to about 30 %.

### Debug information of the tests

The build of the whole suite with full debug information (`debug = true`, the default of the
`dev` and `test` profiles) left a target directory of 52 GB. The same three test binaries as
above, built with setting C from a clean target directory with 4 build jobs, for three levels
of debug information (sizes from `du -sb`; the backtrace of a panic in a test with
`RUST_BACKTRACE=1`):

| `debug` | Target directory (GB) | The three test binaries (GB) | `libmopt_rs` rlib (GB) | Build (s) | Backtrace |
|---|---|---|---|---|---|
| `true` | 2.76 | 1.15 | 0.66 | 393 | functions with file and line |
| `"line-tables-only"` | 1.20 | 0.38 | 0.28 | 285 | functions with file and line (the same 8 frames) |
| `"none"` | 0.46 | 0.06 | 0.11 | 279 | function names only |

Decision: `debug = "line-tables-only"` in `[profile.dev]` and `[profile.test]`: the target
directory is 44 % of that with full debug information and backtraces keep file and line, which
`"none"` loses (a debugger still gets full information with `CARGO_PROFILE_DEV_DEBUG=true`).
The run times of `gfn1_xtb` (38, 198 and 242 s in the order of the table) were taken on a
machine loaded by other work that grew during the measurement and say nothing about the
setting; debug information does not change the generated code.

## Built-in engines: threads and cost

`examples/bench_engines.rs` evaluates each case in rayon pools of 1 and 8 threads (one
evaluation to warm up, then the median of 3 to 20 timed ones, fewer for the costly cases) and
compares the bits of the energy, gradient, Hessian and stress between the two pools. Release
build (`lto = "fat"`, no `-C target-cpu`), with other work running at the same time (load
average 3 to 8 during the runs): differences below about
30 % are noise (the EAM case, whose code did not change, moved by that much between runs).
Structures: caffeine (24 atoms) and taxol (113) of `tests/golden/gfnff.json`, 1331 water
molecules on a cubic grid (3993 atoms, 1331 fragments), the benzene crystal 2x1x1 of
`tests/golden/gfnff_pbc_reference.json` (96 atoms), an fcc copper cluster (864 atoms). GFN1-xTB
starts every SCC from the superposition (`scc_guess=sad`) so that the repeats do the same work.
"Same bits" compares 1 and 8 threads; `tests/thread_independence.rs` checks 1, 2, 4 and 8.

| case | before, 1 thread (ms) | before, 8 threads (ms) | same bits before | after, 1 thread (ms) | after, 8 threads (ms) | same bits after |
|---|---|---|---|---|---|---|
| gfnff gradient caffeine (24 atoms) | 0.24 | 0.24 | yes | 0.16 | 0.17 | yes |
| gfnff gradient taxol (113 atoms) | 8.46 | 9.55 | yes | 8.48 | 8.10 | yes |
| gfnff gradient water 3993 (3993 atoms) | 5924.60 | 4888.83 | NO | 3946.99 | 2283.97 | yes |
| gfnff gradient crystal (96 atoms) | 195.11 | 195.28 | yes | 191.13 | 214.75 | yes |
| gfnff hessian caffeine (24 atoms) | 4.02 | 4.70 | yes | 4.07 | 4.55 | yes |
| gfnff hessian taxol (113 atoms) | 160.71 | 164.90 | yes | 167.96 | 167.94 | yes |
| gfnff numerical hessian caffeine (24 atoms) | 30.51 | 30.11 | yes | 20.65 | 4.10 | yes |
| gfn0 gradient caffeine (24 atoms) | 4.28 | 7.60 | NO | 2.77 | 2.75 | yes |
| gfn0 gradient taxol (113 atoms) | 205.97 | 246.60 | NO | 54.37 | 52.14 | yes |
| gfn0 hessian caffeine (24 atoms) | 46.57 | 128.34 | NO | 25.29 | 13.83 | yes |
| gfn0 hessian taxol (113 atoms) | 15280.76 | 13018.55 | NO | 5555.47 | 2042.20 | yes |
| gfn0 numerical hessian caffeine (24 atoms) | 663.77 | 1140.38 | NO | 422.48 | 72.30 | yes |
| gfn1 gradient caffeine (24 atoms) | 87.68 | 172.54 | NO | 37.49 | 38.20 | yes |
| gfn1 gradient taxol (113 atoms) | 8132.17 | 9116.36 | NO | 1315.88 | 1003.06 | yes |
| gfn1 hessian caffeine (24 atoms) | 211.59 | 484.63 | NO | 108.55 | 84.74 | yes |
| gfn1 numerical hessian caffeine (24 atoms) | 12669.92 | 27767.68 | NO | 5853.01 | 959.69 | yes |
| d3 gradient taxol (113 atoms) | 6.49 | 6.48 | yes | 1.43 | 1.46 | yes |
| d3 hessian caffeine (24 atoms) | 0.62 | 0.82 | yes | 0.66 | 0.64 | yes |
| d4 gradient taxol (113 atoms) | 188.77 | 204.59 | yes | 215.25 | 220.04 | yes |
| d4 hessian caffeine (24 atoms) | 292.25 | 282.48 | yes | 275.13 | 46.53 | yes |
| eam gradient cu864 (864 atoms) | 19.43 | 19.59 | yes | 19.84 | 19.76 | yes |

"Before" is the base of the work (load average 5 during the run), "after" the final code (load
average 4 to 5); a second run of the final code at load average 8 to 9 gave the same bits
and times up to 70 % longer, the unchanged EAM case among them. Peak resident memory of one
water-grid gradient case (topology setup, two pools, `/usr/bin/time -v`): 2.25 GB before,
1.13 GB after. D4 (its three-body term, `O(N^3)`), the periodic GFN-FF (the Ewald sums) and the
analytic GFN-FF Hessian were not changed and cost what they did; the topology setup of GFN-FF
(7 s for the water grid, minutes for the 5696 atoms of the enzyme model: the topology
distances are a Floyd-Warshall loop, `O(N^3)`) was not part of this work either (it is now:
[below](#gfn-ff-topology-setup)).
What changed, by engine (the results differ from before by the order of summation only; every
golden test passes at its tolerance):

- GFN-FF: the derivatives of the coordination numbers are kept as a list of pairs instead of
  three dense `N x N x 3` arrays (about 1.2 GB at 5000 atoms) and contracted once for the
  dispersion, the electrostatics and the bonds; the EEQ is solved by a Cholesky factorization
  of the Coulomb block with the fragment constraints through its Schur complement (`W = L^-1 B`,
  `S = W^T W`) instead of an LU of the bordered matrix; the hydrogen-bond loop visits, for
  every A-B pair, only the H atoms bonded to A or B and those within the reach of the
  threshold of the triple (from a grid of the H atoms), in the same order, so the terms are
  the same; the terms of a few atoms are differentiated without allocations; the pair loops
  (repulsion, coordination numbers, EEQ matrix, electrostatic gradient, dispersion) run in
  fixed chunks of 32 atoms, in parallel from 256 atoms (`pes::native::parallel`). The bonding
  check of every gradient (a second neighbour search to warn about formed or broken bonds) is
  skipped when every atom is within half the margin of a structure searched before (the
  smallest distance of any pair from its bond threshold, for structures without metal atoms,
  whose bonds are those of the full neighbour list alone); its result is then that of the
  search, so the warnings are the same.
- GFN0-xTB and GFN1-xTB: the density and the energy-weighted density are one product of
  matrices over the occupied columns (they were triple loops); the iterations of the SCC skip
  the energy-weighted density; the columns of the analytic Hessians run in parallel, with the
  response densities back-transformed by rectangular products (the block of two empty
  orbitals is zero) and the Mulliken diagonal without a full product; in the GFN0-xTB Hessian
  the second derivatives of the D4 C6 through the CN and the charges are collected per pair and
  formed by one product `V^T M V` instead of a loop over the coordinates per pair; the EEQ
  matrices are factorized once per structure.
- D3: the gradient (every GFN1-xTB gradient) has closed-form first derivatives and contracts
  the CN chain over the pairs of the counting function, instead of hyper-dual Hessians per
  pair and a dense `N x 3N` Jacobian; the Hessian path is unchanged.
- D4: the reference C6 integrals are computed once per pair of elements present instead of
  per pair of atoms; the EEQ is factorized once per structure; the Hessian by differences
  evaluates its displaced structures in parallel.
- Central-difference Hessians (`-calc_opt hessian=numerical` of GFN-FF, GFN0-xTB, GFN1-xTB;
  D4; the rounds of O1NumHess when the calculator allows it) evaluate the displaced structures
  in parallel (`pes::native::fd_hessian`); the displaced SCCs of GFN1-xTB start from the
  charges of the structure itself (before: from those of the previous displacement), which
  changes the Hessian by the convergence of the SCC (below 1e-8 Hartree/Bohr^2).
- Dense kernels (`math::linalg`): faer's default parallelism takes the size of the pool, and
  its products, factorizations and eigendecompositions gave other bits in pools of 1 and 8
  threads (every GFN0-xTB and GFN1-xTB case above, GFN-FF at 3993 atoms). The engines now call
  kernels with a fixed degree of 8 tasks, on one thread for products of fewer than `2^21`
  multiplications, LU and Cholesky factorizations below order 1024 and eigendecompositions
  below order 1536 (`PARALLEL_PRODUCT`, `PARALLEL_ORDER`, `PARALLEL_EIGEN_ORDER`).

Thresholds: chunks of 32 atoms; the pair loops in parallel from 256 atoms (GFN-FF taxol, 113
atoms, runs the chunks one after the other; the 648-atom water grid of the test runs them in
parallel). The kernel thresholds come from `examples/bench_kernels.rs`: square matrices in a
pool of 8 threads, the median of seven, one task against 8 (milliseconds):

| order | product, 1 | product, 8 | eigen, 1 | eigen, 8 | LU, 1 | LU, 8 | Cholesky, 1 | Cholesky, 8 |
|---|---|---|---|---|---|---|---|---|
| 64 | 0.009 | 0.037 | 0.102 | 0.822 | 0.017 | 0.388 | 0.011 | 0.010 |
| 128 | 0.065 | 0.063 | 0.391 | 4.597 | 0.106 | 0.744 | 0.039 | 0.480 |
| 192 | 0.223 | 0.178 | 1.068 | 4.229 | 0.192 | 1.185 | 0.085 | 0.576 |
| 256 | 0.619 | 0.199 | 2.135 | 5.232 | 0.617 | 1.591 | 0.188 | 0.831 |
| 384 | 2.583 | 0.738 | 5.856 | 23.800 | 1.415 | 2.595 | 0.566 | 1.245 |
| 512 | 4.722 | 1.294 | 15.367 | 70.768 | 3.928 | 7.089 | 1.654 | 2.727 |
| 768 | 18.317 | 4.077 | 64.238 | 236.783 | 9.374 | 12.284 | 4.802 | 4.745 |
| 1536 | 151.042 | 32.682 | 879.623 | 767.490 | 81.015 | 85.558 | 30.462 | 17.747 |

Decision: products in 8 tasks from `2^22` multiplications (about `161^3`; 8 tasks lose at
`128^3` and win from `192^3`), LU and Cholesky factorizations from order 1024, the
eigendecomposition (faer's tridiagonalization with its partial sums per task) from 1536. The
choice depends on the sizes alone, so it does not change the bits between pools.

GFN1-xTB from the start of the superposition and from the charges of another structure
(`examples/bench_scc_start.rs`, caffeine and taxol, displacements 0.02, 0.05, 0.1 Bohr):

| molecule | thresholds | iterations from the superposition | from other charges | largest energy difference (Hartree) | largest gradient difference (Hartree/Bohr) |
|---|---|---|---|---|---|
| caffeine | default (charges 1e-10) | 32 | 24 to 29 | 2.3e-13 | 1.7e-11 |
| caffeine | charges 1e-12 | 38 | 30 to 35 | 5.7e-14 | 3.7e-13 |
| taxol | default | 44 | 25 to 29 | 7.1e-13 | 6.4e-11 |
| taxol | charges 1e-12 | 52 | 33 to 37 | 2.6e-13 | 4.4e-13 |

Decision: the defaults stay. The spread is below 1e-12 Hartree and 1e-10 Hartree/Bohr
already, a hundredth of the convergence criteria of any optimizer; tighter charges would cost
6 to 8 iterations per structure (about 20 %) for nothing measurable. A run that must give the
same bits whatever the order of the structures uses `-calc_opt scc_guess=sad`
(`docs/source/calculators.md`, "Threads of the built-in engines").
## Whole commands: faer's default parallelism against sequential

Outside the engines, every product, factorization and eigendecomposition that names no
parallelism takes faer's global setting, whose default sizes the work from the pool of the
call (`docs/source/running.md`, "Threads and reproducibility"). The commands now set it to
sequential. `examples/bench_commands.rs` runs each case in a pool of 1 and of 8 threads
(`-core` alike), with the default (`Par::rayon(threads)`, what the default takes in the pool
of the command) and sequential. Release build, load average 11 to 16 during the run (other
workers building): differences below about 15 % are noise. Wall times (s):

| case | default, 1 | default, 8 | sequential, 1 | sequential, 8 |
|---|---|---|---|---|
| `opt`: taxol (113 atoms), GFN-FF, RS-I-RFO with an exact Hessian at every step, 8 steps | 3.99 | 3.84 | 3.48 | 3.51 |
| `dic`: the same in delocalized internal coordinates | 1.79 | 1.79 | 1.85 | 1.84 |
| `neb`: HCN to HNC, `-p 5` images between the three inputs, GFN0-xTB, 8 iterations | 0.64 | 0.68 | 0.63 | 0.62 |
| `freq`: 343 argon atoms (1029 coordinates), LJ | 4.29 | 4.40 | 4.54 | 4.43 |
| `kinetics`: propagation of 300 states, 897 bottlenecks, 20 times | 1.20 | 1.02 | 1.17 | 1.13 |
| `md`: 125 argon atoms, a bond constraint, 200 steps | 1.32 | 1.38 | 1.30 | 1.40 |

Decision: no call site outside the engines grows by more than the noise, so none was
switched to the kernels of `math::linalg`. The dense work of these commands is either in
the engines (already on the kernels) or below the sizes from which faer splits it (its
tridiagonalization from about order 314, products from `16^3` multiplications), where
8 tasks were slower than one anyway (the table of the kernels above). With the default the
same optimization of a 125-atom argon cluster with exact Hessians gave other last bits in a
pool of 2 threads than of 1 (`tests/thread_independence_commands.rs`, run with the setting
disabled); sequential it gives the same bits in pools of 1, 2, 4 and 8.
## GFN-FF topology setup

The topology distances of xtb's `gfnff_ini` are a Floyd-Warshall loop over the bonded radii in
single precision whose steps skip every pair farther than `tdist_thr` (12 Angstrom) from the
intermediate atom; the edges are weighted, so a breadth-first search over the bonds would not
give its numbers (nor would a Dijkstra search: the sums of single-precision lengths would be
taken in another order). The loop now visits, in step `k`, only the pairs of atoms within the
threshold of `k` (the row of `k`, listed once per step: it does not change in the step, and the
matrix stays symmetric), in the same order, so every number is xtb's. The EEQ of the topology
charges is factorized once per pass and solved again for every pi fragment (xtb factorizes it
for every right-hand side: `2 + picount` LU factorizations of order `N + nfrag`). A test
compares the whole setup with xtb's algorithms on the 173 golden molecules and the periodic
references (`topology::tests::the_setup_is_that_of_the_reference_algorithms`).

`topology::tests::time_of_the_topology_distances` (test build, `MOPT_FULL_MEASUREMENTS=1`,
pool of 16 threads, load average 5 to 7; seconds):

| structure | distances, now | distances, xtb's loop | one EEQ factorization and solve |
|---|---|---|---|
| water grid, 648 atoms | 0.003 | 0.010 | 0.084 (216 fragments) |
| water grid, 3993 atoms | 0.30 | 0.60 | 4.07 (1331 fragments) |
| enzyme model, 5696 atoms | 0.66 | 2.38 | 4.85 (7 fragments) |

So the loop was not what made the setup of large systems slow: its skips already kept it near
`N^2`. The factorizations were: one per pi fragment, each about 5 s at 5696 atoms. The
setup of the enzyme model now takes 34.5 s on one thread, and one energy and gradient 8.7 s
(`examples/bench_commands.rs gfnff`, release, load average 8; peak resident memory 1.7 GB;
the run on 8 threads was stopped by the memory guard while other builds ran). The water grid
of 3993 atoms: setup 23.3 s on one thread and 11.7 s on eight, energy and gradient 8.1 and
5.2 s. What remains of the setup is the two dense LU factorizations of order `N + nfrag`
(xtb's algorithm) and the `N x N` matrices of the distances.

## Verlet lists of the metal potentials

EAM, MEAM and Tersoff searched their neighbours afresh at every evaluation. They now keep a
Verlet list (`neighbors::VerletList`): the pairs within the cutoff plus a skin of 1 Bohr,
from the same linked cells, kept until an atom has moved half the skin, an atom has been
wrapped through the cell, or the cell has changed; a call filters the kept pairs with the
same operations as a fresh search, so the neighbours, their vectors and their order are the
same bits (`tests/verlet_lists.rs`: dynamics and a cell relaxation of copper with EAM and
MEAM, silicon with Tersoff; `neighbors::tests::a_verlet_list_gives_the_bits_of_a_fresh_search`).
Each calculator keeps up to eight lists (structures evaluated in turn, as the images of a
band) behind a lock that is held only to look one up or store one. `bench_commands verlet`:
200 gradients along small random steps, release, load average 9 (seconds):

| system | fresh search | kept lists |
|---|---|---|
| Cu864, periodic | 18.8 | 16.1 |
| copper slab, 500 atoms | 8.2 | 8.1 |

The search is 15 % of an EAM gradient of Cu864 and less in the slab; a dynamics run of Cu864
(`bench_commands eam_md`, 100 steps) took 15.8 to 16.3 s. Skin: 1 Bohr, about 39 % more candidates than the cutoff alone for copper (cutoff 10.8 Bohr,
`(11.8 / 10.8)^3`); other skins were not measured, since the search is a small share of the
gradient at any skin.

## Log files

The file log flushed after every line, behind the lock of the logger; a message of many lines
(the structure of every iteration) was a write per line. It now flushes once per message, so
every message is in the file whole when the call returns (a run that is killed loses no
message it had finished). `bench_commands log`, 20000 messages of 30 lines: 1.24 s flushed per
line, 0.12 s per message. A Lennard-Jones optimization of 64 atoms for 20000 iterations and
100000 steps of dynamics of 8 atoms took 0.95 to 1.06 s and 18.7 to 20.8 s. The trajectory
files are still opened for every frame: their writers live as long as the observers that
hold them, and one observer of the mapper keeps the trajectory of every job it has seen, so a
file held open per writer would keep one file handle per job.