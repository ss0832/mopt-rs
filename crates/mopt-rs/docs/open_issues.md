# Open issues

What is known not to work, or not to be finished, in this release. Each entry says what
happens today and, where there is one, how to work around it. A combination that is refused
is refused with a message that names it; the entries marked *silent* are the ones where a run
completes and something is not as one would expect.

## Constraints and reaction coordinates

- **An IRC that starts from a very flat saddle point held by `-gfix` can fail** in the step
  that restores the constraint (seen on a Lennard-Jones cluster whose imaginary mode is about
  4i cm^-1). In `run_autots` such a failure ends the step for that transition state with a
  warning; the run goes on. It was seen before 2.4.1, whose IRC no longer lets the stiffness
  across the constraints grow with every update of the Hessian (which made an IRC with a
  frozen atom, alone or with a held bond, fail on HCN); whether it still happens has not been
  measured.
- **Hard constraints together with a variable cell are refused in `run_autots` and
  `run_mapper`** (the IRC of atoms and cell holds no constraints), and `-vc_fix` is refused in
  `run_autots`. `optmain`, `relaxedscan`, `nebmain` and `ieipmain` take them.

- **An IRC with one fixed light atom turns the molecule about it** (*minor*). With a single
  frozen atom on a surface that does not change under rotations, the rotations about that atom
  keep the constraint and are zero modes; they are left in the steps (taking them out of the
  Hessian of a step made the path of HCN zigzag, 2.4.1), and the integration error of LQA moves
  the structure along them. HCN with its hydrogen atom fixed (g-xTB, 212 gradients) turns out of
  its plane by 1.4e-4 Angstrom with the projection and 1.8e-4 with the null-space method, and by
  1e-4 to 1e-3 Bohr from run to run with GFN0-xTB; with carbon or nitrogen fixed by 1e-8. The
  energies and the internal coordinates of the path do not see it (test `irc_constraints`).
- **HPC ends short of the minimum with a fixed atom** (HCN, g-xTB, `-fix 1` or `-fix 2`): its
  arrival is judged on the gradient of the interpolant, and it has no final approach; the ends
  lie 0.3 and 0.7 mEh above the minimum that LQA reaches to 1e-7 Eh. Without constraints the
  ends are within 2e-5 Eh of LQA's.
- **A transition-state search from a guess with a frozen atom can end elsewhere** (GFN-FF, the
  HCN guess with one atom fixed, RS-I-RFO or RS-P-RFO with exact Hessians). The projection keeps
  the rotations about the frozen atom in the Hessian of its steps, whose curvature is not zero
  away from a stationary point, maximizes along one of them and "converges" to a minimum (also
  in 2.4.1); the null space has no such mode and climbs until the hydrogen atom leaves. With
  g-xTB both find the transition state.
  The same on a Lennard-Jones cluster of five argon atoms with atom 3 fixed and the distance of
  atoms 1 and 2 held (test `constrained_saddles_ieipmain`): the projection's search of order 1
  from the estimates of GNT and SE-GSM "converged" at the energy of the minimum; within the null
  space both reach the saddle 0.24 mEh above it.

## Workflows

- **A network on a variable cell can depend on the last digits of the input** (*silent*). In
  the copper-vacancy example the push does not react, the guess for the saddle search lies at
  a point of mirror symmetry, and the search either climbs a soft mode of the cell to a
  transition state that leads to a second, strongly deformed minimum, or falls back to the
  start. Both networks are correct as far as they go; the second minimum is found by chance.
  The result does not depend on the number of threads.
- **Step 2 of `run_autots` with a variable cell** has not been compared with `nebmain -vc`,
  which was added last.
- **Following a run with stand-alone commands on the built-in GFN-FF.** The force field
  builds its topology from the structure each command is given, so a follow-up command can
  see another surface than the search did. `run_autots` hands the topology on by itself; with
  stand-alone commands pass `-calc_opt topology=FILE` (the structure of the first command).
  There is no warning when this is forgotten (*silent*).

## Crossing points (`run_automecp`, `run_mapper` with states)

- The report matches the nodes of a path by their energies; on a variable cell nothing
  matches (*silent*).
- Two roots that do not interact are told from a conical intersection by the check of the
  branching plane of a converged search, with two limits (0.1 each) set on a model of three
  atoms and on conical intersections of GFN0-xTB, and measured since on ethylene and benzene
  S1/S2 (cones) and a crossing of water S2/S3 in C2v without a cone (`migration_surfaces.md`);
  a conical intersection whose coupling is so weak that its two states cross as smooth
  surfaces over the displacement of the check (0.01 Bohr) is searched as a crossing without a
  cone. No method with a derivative coupling was there to measure them against.
- A search for a conical intersection with a quasi-Newton Hessian keeps it from stepping
  along the second direction of the branching plane only after a step along it gave a pair of
  negative curvature (`migration_surfaces.md`, "The carried direction without rigid-body
  motions"); the rule (half of the step along it) rests on ozone, four other small molecules,
  ethylene, benzene and the models of the tests.
- A crossing point that the check within the seam finds to be a saddle point on the seam is
  followed down by default in `run_automecp` only; `optmain` and `run_mapper` do so when asked
  (`-modekill`, `crossing_mode_kill`).
- **By projection a search can end at a higher crossing point** (`-constraint_method projection`,
  not the default) when it starts from the model Hessian `lindh`: for the S2/S3 crossing of water with
  GFN0-xTB about 64 kcal/mol above the one that the null space reaches. `-modelhess identity` gave the lower one.
- One start of acetaldehyde for its S1/S2 conical intersection fails after five iterations, whatever
  the first Hessian; the cause is not known.

## ONIOM

- **Microiterations at the default tolerance can keep a saddle search from converging.** What is
  left in the environment moves the gradient of the core: vinyl alcohol with two waters made 200 iterations
  without converging, and `run_mapper` can give up such a transition state (with a warning).
  `micro_tolerance_factor=0.1` (`oniom.md`) helps: 10 iterations.
- **Replicas of the environment** (`micro_replicas`): the number of replicas and the
  temperature have no measured recommendation. The option is off by default.
- In a settings file of `run_mapper`, only the full name of an option of the surface in
  `step1_settings` is handed to the other steps. `oniom_opt` is read as `oniom_options`, but in its own
  step only: step 2 keeps the default, and a step 3 or 4 without it is refused as another
  surface. Write `oniom_options`.

## Optimizers and options

- **Mode kill at a minimum.** The default continuation after removing an imaginary mode can
  advance very slowly along a soft mode (a thousand iterations without convergence in one
  measured case); `mode_kill_method classic` reached the minimum in 59. `run_autots` uses the
  classic form for the ends of its IRC.
- **`lup_max_step` and `method_relax_max_step`.** The relaxation after a two-point search can
  be asked for in two spellings; the older one limits the step of an image to 0.1 Angstrom by
  default, the newer one to the chain's own limit, so the two can take different steps.
- **Atom lists of `optmain`** are read in two places with slightly different rules
  (duplicates are kept by one of them).
- **`"save_pict": false` through the Python MCP server** does not switch the figures of
  `nebmain` off (*silent*). The settings file, the command line and the MCP server of the
  `mopt` binary take `false`.
- **Rigid-body motions of updated Hessians in `tric`** (`-update_proj`). The coordinates of
  `tric` have no basis of the translations and rotations of the whole structure, so its updated
  Hessians are kept as the formulas give them (Cartesian coordinates and `-vc` are projected;
  `ric` and `dic` hold no rigid motions). Likewise the updates of the IRC of a variable cell
  (`-irc` after `-vc`, whose space of plain variables has no atoms) and the Hessian `mnewton`
  keeps for itself in `-vc` (the optimizer of the cell gives its step generators no rigid
  basis) are not projected; the Hessians the cell optimizer keeps are.

## Not available

- Periodic boundary conditions for the built-in GFN0-xTB, GFN1-xTB and GFN2-xTB, and the
  periodic D4 dispersion correction.
- A workflow that repeats a transition-state search over several snapshots of an ONIOM
  environment and reports the spread of the barrier.
- A table of which command supports which kind of surface (molecule, fixed cell, variable
  cell, ONIOM) method by method; the pages of the commands name what each refuses.
- Parameters of their own for the built-in model potentials. `lj` takes `epsilon` and `sigma`
  from the elements (the UFF values of the noble gases He, Ne, Ar, Kr, Xe and Rn, the only
  elements it takes, combined pair by pair) and `emt` the
  parameters of ASE's EMT for its elements, so a pair or an element cannot be given values of
  its own (a model mixture such as that of Kob and Andersen, or a scan over the parameters).
  Planned as options of `-calc_opt`; until then a pair term with named constants is an
  expression of `-ubias` (which `run_biasopt` also takes as its parameters), or an ASE
  calculator with the parameters wanted (`-os ase:module:Class`).

## Performance

- Very long SMILES (a chain of 30,000 atoms, 3,000 molecules in one string) take more than 25 s to
  read; there is no limit and no message.
- The tables of a chain relaxation are opened and closed at every iteration.
- Several callers compute eigenvectors where eigenvalues alone would do.
- The SCC of the built-in GFN2-xTB takes about 780 iterations for W(CO)6 and for a rectangle
  of four hydrogen atoms (fractional occupations): the three runs of ADIIS and CDIIS (with
  the damping raised) end at 250 iterations each without converging, and Broyden mixing,
  tried last, converges in about 30. The result is right (it agrees with tblite); only the
  time is lost.
