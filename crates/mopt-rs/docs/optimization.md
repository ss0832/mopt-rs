# Options of the optimizations

The options of `optmain` that choose how a structure is optimized and what an optimization
leaves; the optimizations inside the other commands take the same ones. The coordinate systems
have a page of their own ([Coordinate systems](coordinate_systems.md)), and so do the bias
potentials ([Bias potentials](bias_potentials.md)).

## Optimization methods (`-opt`)

A method string names one step generator and any number of step enhancers; it is matched as in
MultiOptPy (exact names first, then quasi-Newton families `<family>_<updater>`, then substrings;
an unknown name falls back to FIRE with a warning). Two strings blend two methods by the RMS
force. Differences from MultiOptPy are listed in [migration_optimizers.md](migration_optimizers.md).

Without `-opt` a minimum is looked for with `rsirfo_block_fsb` and a saddle point (`-order 1`
and above) with `rsirfo_block_bofill`; the same holds for the optimizers of the library
when no method is named (Rust: `opt::registry::default_methods`; Python: `Optimizer` and
`VectorOptimizer` without `methods`). MultiOptPy's default, `FIRELARS`, is one of the names.

| Step generators | Names |
|---|---|
| inertial | `fire`, `fire2`, `abcfire` |
| steepest descent | `gradientdescent` (`steepest_descent`), `mwgradientdescent` (mass-weighted) |
| conjugate gradients (line search over the iterations) | `cg`, `cg_pr`, `cg_fr`, `cg_hs`, `cg_dy` |
| adaptive moments | `adam` (with Lookahead), `adamlars`, `adamlookahead`, `adamlookaheadlars`, `radam`, `ranger` (RAdam with Lookahead), `rangerlars`, `adabelief`, `eve`, `prodigy` |
| limited memory | `lbfgs`, `tr_lbfgs` (trust region) |
| Gaussian process, minima and saddle points (`-order`; saddle points need a Hessian: `-fc`, `-modelhess`) | `gpmin` |
| quasi-Newton, minima and saddle points (`-order`) | `rsirfo_<updater>`, `crsirfo_<updater>`, `rsprfo_<updater>`, `mf_rsirfo_<updater>` (mode following; `smf_`, `mwmf_`, `mwsmf_`; options `:index:ema0.5:grad0.3`), `newton_<updater>`, `mnewton_<updater>`, `ccqn` (saddle points, `-order 1` understood; along the lowest mode of the Hessian, `-ccqn_bonds`, or `-ccqn_product`) |
| dimer method, saddle points of order 1 only, gradients alone (`-order 1`; below) | `dimer` |
| high-index saddle dynamics, saddle points only (`-order 1` and above; the directions from the optimizer's Hessian, exact with `-fc 1`; block Bofill unless another updater is named; [high_index_saddles.md](high_index_saddles.md)) | `hisd`, `ggad` |

Updaters: `bfgs`, `fsb`, `bofill`, `msp`, `sr1`, `psb`, `flowchart`, their `cfd_`, `_dd`, and
`block_` forms (for example `rsirfo_block_fsb`).

| Step enhancers (substrings of the method string) | Effect |
|---|---|
| `lars`, `lookahead` | layer-wise rate scaling; slow/fast points |
| `linesearch` | strong Wolfe line search along the step, one trial point per iteration |
| `gdiis`, `c2diis`, `kdiis`, `ediis`, `adiis`, `gediis` | DIIS extrapolation and interpolation |
| `coordinate_locking`, `component_wise_scaling` | work on a subset of the coordinates; per-coordinate factors (first-order methods) |
| `geodesic_step` | follow the geodesic of the bond-length metric |
| `gpr_step`, `gan_step`, `rl_step` | step refinement on a Gaussian-process model; adaptive step scaling (adversarial, policy-based) |
| `trim` | trust-region image minimization for steps beyond the trust radius (Hessian-based methods) |
| `perturbation` | annealed thermal noise |

For example `-opt rsirfo_block_fsb_gdiis`, `-opt lbfgs_linesearch`, `-opt cg_pr`,
`-opt fire2 rsprfo_bofill`. Every method can also be used on its own: `mopt_rs.StepMethod`
(Python) and `opt::stepper::Stepper` (Rust) propose steps for points supplied by the caller,
and the generators, enhancers, and their kernels are public types of `mopt_rs::opt` and
`mopt_rs::math`.

`-opt list` prints every method there is (the families, the Hessian updates, the methods
found by name, and the enhancers) and exits; it reads the tables of the method registry, so
it is always complete.

In every iteration of a method that keeps a Hessian, `optmain` writes to `mopt.log` what that
Hessian is and its eigenvalues in ascending order. The line is `Hessian update: NAME` after an
applied quasi-Newton update, and otherwise says why there was none:
`Hessian: the initial one (no update before the first step)`,
`Hessian: model Hessian 'NAME'`, `Hessian: exact, computed at this structure`, or
`Hessian not updated (REASON); the eigenvalues are those of the Hessian kept` (a step or a
change of the gradient below `1e-10`, a pair with `s . y <= 0` that the update does not take,
an update undone by the guard of a saddle-point search). A method without a Hessian (FIRE,
L-BFGS, ...) says once `No Hessian is kept by 'NAME': no eigenvalues are shown.` Where the
eigenvalues cannot be computed, the log says so with the error, and RS-I-RFO says when it
falls back to the unit matrix or to a steepest-descent step. (Up to 2.1.1 only an iteration
with an applied update showed a line and eigenvalues; the first iteration and every iteration
without an update showed neither.) These curvatures are in the optimizer's coordinates, before adding bias
curvature or applying step projections. Variable-cell runs include the scaled lattice
coordinates. The spectrum follows the step radius, with eight decimal places and the cutoff
`|λ| > 1e-10`. One spectrum is written per iteration: in an iteration with an exact Hessian
(`-fc N`) it is that of the exact Hessian with the translations and rotations taken out, and
the updated spectrum is not written (the update line still is); otherwise it is that of the
updated Hessian. (Up to 2.1.0 both were written one after the other under the same heading, the
updated one first and with the rigid-body curvatures in it.) Vibrational frequencies are
reported separately.

### Transition states without Hessians (`-opt dimer`)

```text
optmain guess.xyz -os gfn1xtb -order 1 -opt dimer -follow tangent.xyz
optmain guess.xyz -os gxtb -order 1 -opt dimer:step0.15:rotations6
```

At every structure the axis of a dimer is turned to the direction of lowest curvature by
gradients at structures displaced from it (all directions taken there are kept, and the axis is the
lowest mode in their space: the Lanczos method), and the structure moves uphill along the axis (a
Newton step with the curvature found; the longest step while that is still positive) and by an L-BFGS
step downhill across it. No Hessian is needed. Where one is at hand (`-fc`,
`-modelhess`) and no direction is followed, its lowest mode is the first axis; the steps do not
use it. Every rotation costs one gradient, so an iteration
costs one gradient for the structure, one for its curvature and up to `rotationsN` more.

| Option after `dimer:` | Default | Meaning |
|---|---|---|
| `stepX` | 0.2 | the longest step (Bohr) |
| `separationX` | 0.01 | the displacement of the structures of the dimer (Bohr) |
| `rotationsN` | 16 | rotations at most at one structure |
| `firstN` | 20 | rotations at most at the first structure |
| `angleX` | 1 | the axis is good when the next rotation would be smaller than this (degrees) |
| `memoryN` | 20 | the pairs of the L-BFGS memory |

Whether the converged structure has one imaginary mode is found, as for every method, by the
exact Hessian of `-freq` or of the checks of `run_autots` and `run_mapper`. The method converges
to the saddle point its start and its first axis lead to: give it the direction of the reaction
(`-follow`), which `run_autots` and `run_mapper` do from the path (`"opt_method": ["dimer"]` in
`step3_settings`). Where a Hessian is cheap, RS-I-RFO needs far fewer iterations.

Measured with g-xTB on ten starts (transition states of HCN, of three rearrangements of allyl
vinyl ether, and of the addition of chlorobenzene to Pd(PH3), every coordinate displaced at random by
0.06 Angstrom), without a direction to follow:

| Search | Gradients | Exact Hessians | Not converged in 300 iterations | Time |
|---|---|---|---|---|
| `-fc 5` | 110 | 26 | 0 | 10 s |
| model Hessian (the default) | 1824 | 0 | 2 | 41 s |
| `-opt dimer` | 1793 | 0 | 0 | 37 s |

Two of the ten dimer searches ended at another transition state (0.6 below and 1.7 kcal/mol above).

### The rigid-body motions of updated Hessians (`-update_proj`)

A quasi-Newton update fits the Hessian to the pair of the last step and the change of the
gradient. The pair joins two structures, and it is not orthogonal to the translations and
rotations of the newer one, so every update puts curvature along them, which a surface that
does not change under rigid motions does not have. With `-update_proj on` (the default) the
kept Hessian is projected after every update, `H <- P H P` with `P = I - D D^T` and `D` the
orthonormal rigid-body basis of the structure the update arrived at (`math::projection::
project_out_basis_mat`; `opt::update::project_out_rigid`). An exact Hessian is projected the
same way when it is taken over, whatever the option says. The Hessian that is projected is the
one that is kept: the next update starts from it, the trust radius predicts the energy change
with it, the log shows its spectrum, and later stages that take the Hessian of a run (the
optimizations after a chain, `relaxedscan`) get it. A Hessian whose update was skipped (a pair
with `s . y <= 0`, or one undone by the guard on the negative curvatures of a saddle search)
is projected with the newer structure as well. `-update_proj off` keeps the updated Hessians
as the formulas give them, as mopt-rs 2.1.0 and MultiOptPy do (the exact Hessians are still
projected).

The rigid-body basis is that of the step generators: three translations and three rotations,
two rotations for a linear structure, the translations only in a periodic cell (and the
rotation about the axis of a wire). The option applies to

- the optimizer of structures (`optmain` and everything built on it: TS searches, crossing
  points, ONIOM, `run_autots`, `run_mapper`, `ieipmain -mf`, `confsearch`, `relaxedscan`, ...)
  and the Hessian `mnewton` keeps for itself;
- variable-cell runs (`-vc`): the rigid motions of the atoms and the cell
  (`VariableCell::rigid_modes`, restricted as for the exact Hessian where `-fix` or `-vc_fix`
  pin translations or rotations);
- the quasi-Newton steps of the images of a chain (`nebmain`, the chains of the two-structure
  methods and of the mapper), each image with its own basis;
- the IRC (`ircmain`, `optmain -irc`): the Hessian of each side and that of the hypersphere
  minimizations of GS2 and of the first step, in mass-weighted coordinates;
- the LQA steps of DS-AFIR (the rigid motions and the fixed variables, as its steps take them
  out);
- `mopt_rs.StepMethod` / `opt::stepper::Stepper` when a basis is given (`rigid_basis=` of
  `propose`; none by default).

Nothing is taken out where there is nothing to take out or where it would be wrong:

- plain variables (Muller-Brown and the other objectives of `-os`), and surfaces that change
  under rigid motions (`Calculator::is_rigid_body_invariant` is false, or a bias potential is
  not invariant): their curvature along those directions is real;
- constraints that pin the frame (`-fix`, fixed Cartesian components, the frozen atoms of a
  chain): their own projection takes care of the frame, as it did before. In the IRC, taking the
  rotations about a fixed atom out of every update spoilt the path of HCN with its carbon atom
  fixed (17 and 28 steps of higher energy against 0 and 2), so the IRC follows the optimizers
  here;
- internal coordinates (`ric`, `dic`): they hold no rigid motions. `tric` has the translations
  and rotations of every fragment among its coordinates, but no basis of the rigid motions of
  the whole structure in them; its updated Hessians are kept as they are (an open issue, see
  [open_issues.md](open_issues.md));
- the `hessian_update` tool of the MCP server, which returns what a formula gives for the
  matrices it is handed.

The model Hessians are unchanged: the rigid-body curvature some of them add on purpose, and
their projection away from periodic cells, stay as they were; the first update projects them.
The initial identity matrix of a run without a model Hessian likewise stays until the first
update.

Measured on the IRC of HCN with GFN0-xTB (`ircmain -irc_step 0.1`, LQA, from the transition
state of `optmain -order 1 -fc 1 -tcc`): with the option on, no step was taken again on either
side (a point of higher energy, or one past the floor of the valley); with it off, 4 steps
without constraints and 5 with the C-N distance held (`-pc bond 1,2`). With the carbon atom
fixed (`-fix 1`) nothing is projected and both settings take the same path.

### The trust radius of RS-I-RFO (`rsirfo_<updater>:sella`, `:multioptpy`)

By default (and with `:multioptpy`) RS-I-RFO keeps the trust-radius rule of mopt-rs 2.1.1 and
MultiOptPy: the radius (0.5 Bohr for minima, 0.1 Bohr for saddle points, at most that) grows by
1.2 whenever the ratio `rho` of the actual to the predicted energy change exceeds 0.75 and
halves below 0.25 (below a gradient norm of 0.01 the factors depend on the lowest curvature),
and the outer trust radius of the optimizer caps every step as well.

From 2.2.0 `rsirfo_<updater>:sella` (for example `-opt rsirfo_block_bofill:sella`) sets the
trust radius by the rule of Sella instead (E. D. Hermes, K. Sargsyan, H. N. Najm, J. Zador,
J. Chem. Theory Comput. 2019, 15, 6536; 2022, 18, 6974). After each step the radius becomes

- `1.15 |s|`, if that is larger than the radius, when the prediction was nearly exact
  (`1/1.035 < rho < 1.035`);
- `sigma |s|` when it was far off: `rho < 1/100` or `rho > 100` with `sigma = 0.9` in a
  minimization, `rho < 1/5` or `rho > 5` with `sigma = 0.65` in a saddle-point search;
- unchanged otherwise.

`|s|` is the size of the last step, not the radius before it. In a minimization the size is the
length of the step and the radius starts at 0.5 Bohr; in a saddle-point search in Cartesian
coordinates it is the largest displacement of an atom (Sella's "restricted atomic step") and
the radius starts at 0.1 Angstrom, and the step is the restricted step on the sphere whose step
moves no atom farther than that. The radius has no upper bound unless `-tr` gives one, and no
lower one above `1e-4`; the method limits its steps itself, so the outer trust radius of the
optimizer applies only with `-tr` (as for the other methods that do so). The two metrics were
chosen by the measurements in [benchmarks.md](benchmarks.md) ("RS-I-RFO against MultiOptPy"):
the largest atomic displacement was better for the transition states and worse for the minima.

What it gains and what it costs (benchmarks.md): on 16 cases of MultiOptPy's test set with
GFN2-xTB from three starts each, 5270 iterations against 5419 with the default rule
(MultiOptPy 1.21.2: 5234), and the aldol transition state with exact Hessians (`-fc 1`, `3`,
`5`) in 68 iterations against 106. What it costs: its transition-state searches start with a
step of 0.1 Angstrom on every atom and no outer cap, which on soft or flexible systems leaves
the basin of the guess. The LJ7 exploration of `run_mapper` (30 jobs) found 3 minima and 3
transition states with it against 4 minima and 5 transition states with the default (22 of 36
searches ended on the same lowest transition state, 2 on minima), and the transition state of
the ethyl Cope rearrangement in `confsearch -tsconf` (GFN0-xTB) was not converged as a saddle
point. On the gradient projection of two states (`-mf opt_meci`, `opt_mesx`, also in fixed
periodic cells) the energy change it rates the steps by is not that of the function the step
follows, and the searches did not converge (the default judges them by the merit function of
the projection). Keeping the outer cap, or bounding the step length in saddle searches as
well, restored the exploration and the Cope transition state, not the crossing searches
(benchmarks.md, "Costs of `:sella`"). It is therefore an option for one-surface optimizations
of molecules, not the default.

`crsirfo_<updater>` is `rsirfo_<updater>` and takes the same options; the mode-following
RS-I-RFO (`mf_rsirfo_` and its variants) and CCQN always use the default rule.

### The pairs of a block update (`rsirfo_block_<update>:pairs2:window12`)

The block updates (`block_fsb`, `block_bofill`, `block_bfgs`, and their weighted, damped, and CFD
forms) keep the latest secant pairs and impose several of them at once
([migration_optimizers.md](migration_optimizers.md)). From 2.2.2 their sizes can be given after `:`
in the name of any method that takes a Hessian update, in any order and together with its other
options:

| Option | Default | What it sets |
|---|---|---|
| `pairsN` (or `pairs=N`) | 1 in the optimizers (4 up to 2.2.1), 4 in the chains | the most pairs imposed at once (N from 1; 1 is a single-secant update, as MultiOptPy's block updates are in effect) |
| `windowN` | 8 | the latest pairs that are kept, of which the imposed ones are chosen: from the newest to older ones, each far enough from the newer (N from 1; with `pairsN` alone at least N; it matters with more than one pair) |
| `independenceX` | 0.1 | the sine of the smallest angle between the steps of pairs imposed together (0 to below 1; larger values leave more pairs out: 0.5 is 30 degrees) |
| `unscaled` | off | the pairs as they are, with MultiOptPy's thresholds, instead of divided by the lengths of their steps |

From 2.2.2 the optimizers impose one pair unless `pairsN` says otherwise: four pairs together took
more iterations and found fewer transition states than one ([benchmarks.md](benchmarks.md), "Pairs of
the block updates of RS-I-RFO"), and their steps were behind the energy jumps of 2.2.0;
`rsirfo_block_fsb:pairs4` is the update of 2.2.1. For example
`-opt rsirfo_block_bofill:pairs2:window12:independence0.5`. More pairs than the window
holds are refused, and so are these options with an update of one pair (`rsirfo_bofill:pairs2`).
The history is cleared when an exact Hessian arrives, whatever its size.

### Steps that are taken back (`rsirfo_<updater>:noreject` keeps them)

From 2.2.1 RS-I-RFO (and its mode-following form) takes a step back when the energy rose by much
more than the quadratic model allows. MultiOptPy and mopt-rs up to 2.2.0 keep every step and only
shrink the radius. The step is taken back when the rise exceeds `2 C` by more than 1e-3 Hartree in
a minimization, 2e-3 Hartree in a search for a saddle point. `C` is the climb that the model
foresaw: with the step taken apart into the eigenvectors of the Hessian, the sum of
`g_k s_k + lambda_k s_k^2 / 2` over the modes in which it is positive. A minimization climbs in no
mode (`C = 0`), so there every rise above the margin is taken back; a saddle search climbs along
the modes that it follows, and only a rise beyond that is.

The optimizer then goes back to the structure before the step (nothing is evaluated again), puts
the secant pair of the step into the Hessian, and makes the next step from there at most 0.1 to
0.5 times as long: up to the minimum of the parabola through the two energies and the slope, in a
saddle search by the cube root of the ratio of the changes that the model foresaw to its error.
When that step goes as the model foresees, the radius returns to half of what it was before, the
value that the trust-radius rule leaves after a bad step. At most six steps in a row are taken
back, none shorter than 0.02 Bohr, and none on the surfaces of two states or on the relaxed
surface of ONIOM microiterations (whose environment stays as it was relaxed for the last
structure). An exact Hessian computed at a structure that is left is computed again at the next
one. The log says what was done; the iteration is listed with the structure and the energy of the
structure before, which the path of a `run_mapper` job does not repeat. A minimization in which a model Hessian or a rough start sends steps into repulsive
walls gains by it, and each step taken back costs its evaluation (benchmarks.md).

### Structures of several molecules (`rsirfo_<updater>:fixedframe` is the frame of space)

A molecule far from the others turns almost freely, and in Cartesian coordinates that misleads a
quasi-Newton method: a step along the tangent of a rotation makes the bonds of the molecule longer
by about `s^2 / 2r`, the gradient of the turned bond is compared with that of the unturned one, and
the update puts a coupling of the rotation to the stretch into the Hessian. Later steps then press
the bond together. In a run of `run_mapper` on a hydroformylation catalyst the bonds of separated
H2 and CO fell to 0.40 and 0.80 Angstrom, and single steps raised the energy by up to
128 kcal/mol (benchmarks.md, "Steps taken back, and several molecules").

From 2.2.1 RS-I-RFO in Cartesian coordinates makes its steps and updates in the frames of the
molecules:

- A step is taken apart, molecule by molecule, into a translation, a rotation vector `theta`, and a
  deformation `d` orthogonal to both (unit weights), and is carried out with the exact rotation:
  an atom at `c + r` (`c` the centroid of the molecule) goes to `c + t + R(theta) (r + d)`. A
  rotation changes no bond.
- The gradient, the Hessian and the stored pairs of the update that belong to the structure before
  the step are turned with the molecules (`g -> T g`, `H -> T H T^T`; `T` turns the part of a
  vector within each molecule by `R` and leaves its mean, the net force, as it is), and the update
  takes `T s` and `g' - T g`. A molecule that turned without a change of its shape leaves no change
  of the gradient. The rotation itself stays in the step: the curvature that the other molecules
  give it is learned as before.
- An exact Hessian gets the term of the gradient that the second derivatives along such steps have
  beside it (`sum_a g_a . [theta x (theta x r_a) / 2 + theta x d_a]` is half of its quadratic form),
  which is zero at a stationary point. Reports, checks of the order of a stationary point and
  frequencies use the Hessian itself.

Atoms of one molecule and one molecule in a run are treated as before (a single molecule takes the
same path as in 2.2.0, step for step, until a step is taken back). Linear molecules have two
rotations, single atoms none. So that nothing jumps where two molecules become one or one falls
apart, a rotation is followed with a weight between 0 and 1, the rest of it staying a displacement
along straight lines. With distances in units of the sum of the covalent radii, atoms closer than
1.6 belong to one molecule, and the weight falls to zero as the nearest atom of another molecule
comes from 2.0 to 1.6 and as the longest of the bonds that hold the molecule together goes from
1.3 to 1.6. Where the number of molecules changes the weight is therefore zero, and the treatment
is that of Cartesian coordinates on both sides; coordinated ligands and the half-made bonds of most
transition states are within 1.6. The rotation about the axis of a nearly linear molecule is
weighted in the same way.

It is not done with constraints, in a periodic cell, on a surface that is not invariant under
rotations, on two states, with fragments (`-of`), with an enhancer, or in other coordinates
(`-coord auto`, `tric` and the like have rotations of fragments of their own). It shortens the
searches for saddle points with exact Hessians and the minimizations of separated molecules; a saddle
search without exact Hessians at a flat saddle point of hydrogen-bonded molecules took more
iterations with it (benchmarks.md).

### Refining the lowest modes in saddle-point searches (`rsirfo_<updater>:davidson`)

A quasi-Newton update learns curvature along the steps only, and near a transition state the
updated Hessian can lose the negative curvature the search climbs along. With `:davidson` (for
example `-opt rsirfo_block_bofill:davidson -order 1 -modelhess`) the optimizer refines the
lowest modes of the kept Hessian from gradients at displaced structures, the iterative partial
diagonalization of Sella: Hessian-vector products `H v = (g(x + eta v) - g(x)) / eta` with
`eta = 1e-3` Bohr, the lowest Ritz pairs of the products in a growing subspace whose new
direction is the Jacobi-Davidson correction preconditioned with the kept Hessian (the model
Hessian at the first iteration), until every Ritz pair of interest has a residual below
`0.1 |theta|` or 20 gradients were taken; the products are then imposed on the kept Hessian by
a multi-secant Powell-symmetric-Broyden update after the quasi-Newton update of the
iteration. A refinement is made at the first iteration and again when the kept Hessian has
fewer negative curvatures than the saddle order, at least three iterations after the last one
(or after an exact Hessian); never in an iteration with an exact Hessian (`-fc`). It applies to
saddle-point searches in Cartesian coordinates without constraints on a surface of one state.

Each displaced gradient is a line of the log, `Lowest-mode refinement: gradient K at a displaced
structure requested`, under the same iteration number (the structure and its energy are those of
the iteration), and the iteration that follows says `Lowest modes refined from K gradient(s) at
displaced structures; lowest curvatures ...` and `Hessian: lowest modes refined ...`; the
gradients are counted in `Evaluations (...)`. Code and tests: `opt::lowest_mode`,
`tests/lowest_mode_refinement.rs`. It is not on by default: on the aldol transition state from
a model Hessian it lowered the gradients of the three starts together from 189 to 97, but
raised them on two of the three (benchmarks.md).

The TS-BFGS update of Sella (Bofill's) can be named as well: `rsirfo_ts_bfgs`. Measured on the
aldol transition state it is not better than block Bofill (benchmarks.md).

## Coordinate systems (`-coord`)

| Name | Coordinates |
|---|---|
| `cart` (default) | Cartesian |
| `ric`, `dic` | redundant and delocalized internal coordinates |
| `tric`, `tric-p` | translation-rotation internal coordinates (delocalized, and their primitive set): internal coordinates inside each fragment, translation and rotation of each fragment |
| `tric-cart`, `tric-cart:WEIGHT` | TRIC stacked with the Cartesian coordinates times a weight (0.1), delocalized |
| `auto` | `tric-cart`; Cartesian coordinates for atoms without bonds, periodic networks, dense bonding, and more than 300 atoms; chosen again when fragments join or part |

Calculators always receive Cartesian structures. Coordinates that break down during a run
(a fragment turned by 90 degrees, an angle that became linear, lost rank) are set up anew at
that structure. The measurements behind the default weight and the rule of `auto` are in
[coordinate_systems.md](coordinate_systems.md): with a model Hessian (`-modelhess`), internal
coordinates take about 40 % fewer iterations than Cartesian ones for molecules and complexes.

## The first Hessian of a minimization (`-modelhess`)

A search of a minimum (`optmain`, and the commands built on it) starts from the model Hessian
`lindh2007d3`, which costs no calculation, and renews it every 50 iterations (`-mfc`). `-modelhess NAME`
takes another model (`-modelhess` alone is `lindh2007d3`; `fischerd3old` in MultiOptPy and up to 2.5.0) and `-modelhess identity` the unit matrix, the start of MultiOptPy and of mopt-rs up to 2.5.0.
A search for a crossing point (`-mf opt_mesx`, `opt_meci`, and those of `run_mapper` and `run_automecp`) starts from
`lindh`, which goes through the projection like an exact Hessian of both states. Exact Hessians (`-fc`, `-ih`),
searches of saddle points, the other functions of several states (`-mf seam`, `avoid`, ...), methods without a Hessian, methods with a start of their own, and a single atom are not affected. The class `Optimizer` of the
Python package and `OptimizerSettings::default()` of the Rust library have the same default;
`model_hessian="identity"` (Python) and `start_from_model: false` (Rust) give the unit matrix.

The models describe bonds and have hardly any curvature between molecules that lie apart. Every inner motion gets at
least 1e-3 Hartree/Bohr^2 (not with `legacy_` models and `ts`): two water molecules took 19 iterations with it and 62
without, three 64 and 111 (`lindh2007d3`, GFN2-xTB). The tables below were made without it. With it, `lindh2007d3`
takes 836 (g-xTB) and 1047 iterations (GFN-FF) for the 18 structures of the first table, `lindh` 712 and 867, and all converge;
`lindh` ended 2.4 to 2.8 kcal/mol higher than `lindh2007d3` for three of them with g-xTB.

With the unit matrix the displacement a step is expected to make is the force itself. In a soft
molecule or complex the criteria of the displacement are then met wherever those of the force are,
however far the minimum is. Measured on 18 structures (small and flexible molecules, clusters of
molecules, palladium complexes, an anion, a slab; default criteria, at most 500 iterations):

| First Hessian | iterations with g-xTB | with GFN-FF | not converged |
| --- | --- | --- | --- |
| unit matrix (`identity`) | 1037 | 1565 | 1 and 1 |
| `lindh2007d3` | 778 | 1082 | none |
| `lindh` | 752 | 940 | none |
| `swart` | 1003 | 1115 | none |
| `schlegeld3` | 1009 | 1193 | 1 and 1 |
| `fischerd3old`, `fischerd3` | 1064 | 1219 | 1 and 1 |
| `gfnff` | 1358 | 773 | 2 and none |

The low count of the unit matrix with g-xTB comes from runs that stopped early: an aldol complex 6.2, an
SN2 complex 1.8 kcal/mol above the minimum that the models reach. `lindh` needs a few iterations less than
`lindh2007d3`, but took the largest cluster to minima 11 (g-xTB) and 16 kcal/mol (GFN-FF) above the lowest one found. The models
renewed only at the start gave no clear gain (767 and 1266 with `lindh2007d3`). For twelve
conformers of flexible phosphines (tight criteria, g-xTB, all converged) `fischerd3old` needed the fewest: 934, `lindh` 986,
`lindh2007d3` 1206; from the unit matrix the four of them that were tried took 336 to 363 each, against 66 to 123.

Searches for crossing points: iterations summed over the searches, organic molecules of 3 to 14 atoms, default criteria.

| First Hessian | 47 crossings of singlet and triplet (g-xTB) | 18 conical intersections of S1 and S2 (GFN1-xTB) |
| --- | --- | --- |
| unit matrix (`identity`) | 3282 | 1158 |
| `lindh2007d3` | 2766 | 1084 |
| `lindh` | 2527 | 820 |

All but one converged (the same start failed with each), and the lowest crossing point of a start was missed 5, 3 and
4 times. Complexes of metals and periodic cells were not compared.

## Starting from a Hessian in a file (`-ih`)

```text
optmain  ts_guess.xyz -os ... -order 1 -ih guess.hess     # ORCA .hess
optmain  start.xyz    -os ... -ih hessian.npy             # numpy.save
ircmain  ts.xyz       -os ... -ih ts.fchk                 # Gaussian formatted checkpoint
freqmain x.xyz        -os ... -ih hessian.txt             # numbers only
freqmain x.xyz        -os gfnff -ih hessian -spc_energy -76.3268   # xtb's hessian file
```

`-ih FILE` gives the Hessian a run starts from: the first Hessian that is asked for (at
the first point of an optimization, at the saddle of `ircmain`, at the structure of
`freqmain`) is the one of the file, with the energy and the gradient from the calculator.
The file is a NumPy file of a square matrix, an ORCA `.hess` file, the file `hessian` of xtb
(`$hessian` and the full matrix), a Gaussian formatted checkpoint file or output (a frequency
job with `#P`), or numbers only (the square row by row or its lower triangle; lines that begin
with `#` are skipped). It is in Cartesian
coordinates, Hartree/Bohr^2, with the atoms in the order of the structure (what ORCA and
Gaussian write; a NumPy or text file has to be in these units), and for the structure the
run starts from: nothing checks that. In an optimization the Hessian is updated from
there; `-fc N` still asks the calculator every `N` iterations (not at the first point),
and a model Hessian (`-modelhess`) is not used together with `-ih`. `freqmain -save_hessian` and
`optmain -freq -save_hessian` write the Hessian of their analysis as such a file (`hessian.npy`), with
the bias potentials of the run in it. Not with `-mf`,
`-vc`, or plain variables. From Rust: `io::hessian_file::read_hessian_file`,
`pes::given_hessian::GivenHessian` (any calculator, its first Hessian from a matrix).

Thermochemistry from the Hessian of another program: `freqmain` takes the frequencies from
the Hessian of `-ih` at its input structure; the calculator of `-os` then gives only the energy
and the gradient, so a cheap one (`gfnff`) does, with `-spc_energy` giving the electronic energy
of the other program for the thermochemistry. The modes and intensities of the output of that
program are also shown by `moledit` ([moledit.md](moledit.md)).

## Following a given direction (`-follow`)

```text
optmain guess.xyz -os gfn1xtb -order 1 -fc 5 -follow tangent.xyz
```

`-follow FILE` (an xyz file of displacements, any length, Cartesian) makes a
transition-state search take the Hessian mode closest to that direction uphill and then
track it by overlap, instead of the lowest mode: the RS-I-RFO methods become their
mode-following variants (`mf_rsirfo_*`). The direction can be the tangent of a chain at the
image the search starts from. With ONIOM microiterations, a file of the whole system is cut
to the core. With `-opt dimer` the direction is the axis the first rotations start from.

It is off by default, also with ONIOM. Measured on the transition-state candidates of AutoTS,
with `-order 1 -fc 5 -tcc -tr 0.2 -ns 300` and the chain tangent at each candidate:

| candidate | without `-follow` | with `-follow` |
|---|---|---|
| aldol reaction, candidate 3 (GFN1-xTB) | 17 iterations, one imaginary frequency (-254 cm^-1) | 300 iterations, not converged |
| aldol reaction, candidates 1 and 2 | 300 iterations, not converged | 300 iterations, not converged |
| Claisen rearrangement in water, candidate 1 (ONIOM GFN1-xTB:GFN-FF) | 15 iterations, -417 cm^-1 | the same run (the tangent picks the lowest mode) |

## Stationary points of the order asked for (`-modekill`)

An optimization ends where the gradient vanishes. A search for a transition state (`-order
1`) can end at a saddle point of order 2, by symmetry or because the Hessian in use never
showed the second mode, and a minimization can end on a saddle point. With `-modekill` (off
by default) the Hessian is requested at the converged structure, its imaginary modes are
counted, and when there are more than `-order` asks for, the structure is moved by 0.1 Bohr
along the surplus modes (the lowest `-order` ones are kept) and the optimization goes on from
there with that Hessian. A mode is imaginary where the eigenvalue of the mass-weighted
Hessian (the masses of the atoms; translations and rotations projected out in the mass-weighted
space) is below minus 1e-8 Hartree/(Bohr^2 amu), MultiOptPy's `saddle_check`, about 0.51
cm^-1: the criterion of the IRC, of the mapper, and of the count of imaginary modes of `-freq`
(`normal_modes.txt`, the summary of a run, confsearch) as well, so a mode as flat as that is
tolerated and one of 2 cm^-1 is not. In coordinates other than Cartesian without constraints
the Cartesian Hessian of the surface is examined and the step goes in Cartesian coordinates;
plain variables have unit masses. The log names the wavenumber of every mode it leaves. This is repeated at every convergence, at most ten times; from the third time on the displacement is doubled up to 0.5 Bohr, since a soft mode has forces below the thresholds on a long slope. The log
has a line for every check that changes something. It needs Hessians from the calculator (its
own, finite differences, or `-modelhess o1numhess`); a structure with fewer negative
curvatures than asked for is reported and accepted. In Python: `Optimizer(...,
mode_kill=True)` and `optimize_variables(..., mode_kill=True)`.

A search for a crossing point (`-mf opt_mesx`, `-mf opt_meci`) without constraints is judged
within the seam: once it converged, the vibrations within the seam are analysed as `freqmain -mf`
does it (for a conical intersection with the branching plane from gradients at displaced
structures), and where more modes are imaginary there than `-order` asks for, the structure is
moved along them and the search goes on, with an exact Hessian at the displaced structure. Each
saddle point on the seam that is left is written to `seam_saddle_1.xyz`, `seam_saddle_2.xyz`, ...
in the run directory. The search keeps its own method (`-modekill_method hisd` is refused there).
With constraints the optimizer judges the Hessian of the projected surface in the space they leave.

For a standalone minimization, `optmain input.xyz -modekill` uses the selected
minimizer up to its first stationary point. If excess negative curvature is
detected, the displaced point descends with order-zero HiSD, then undergoes a
new Hessian check. An already verified minimum ends at the first check.
Use `-modekill -modekill_method classic` to displace along the same modes and
continue with the originally selected optimizer. Use `-modekill -modekill_method hisd`
to select HiSD explicitly. At positive order, the default is classic. Explicit HiSD follows the retained unstable directions after the displacement. The method option alone does not enable mode kill.
The mapper has its own classification of IRC endpoints.

Example (`tests/numerical_safeguards.rs`): ethylene placed symmetrically at peroxyacetic acid
converges, with GFN0-xTB and `-order 1`, to a saddle point of order 2 with both O-C distances
at 1.86 Angstrom; with `-modekill` the run goes on to the transition state of the epoxidation
(1.79 and 2.06 Angstrom, one negative curvature).

## Stress of periodic cells

In a periodic run, each Cartesian geometry in the optimization log is followed
by a blank line and the current lattice vectors `a`, `b` and `c`. Their Cartesian
components use the atomic coordinate columns and are in Å. The `pbc` flags
below them refer to those three vectors in order.

For a periodic cell the built-in potentials return the stress with every evaluation
(`EvalOutput::stress`; for slabs and wires per volume of the stored cell, so that only
`V sigma` means something): `sigma = (1 / V) dE / d(strain)` in
Hartree/Bohr^3, negative under compression, which is the convention of ASE. EMT, EAM, MEAM,
Tersoff, Lennard-Jones with a cutoff, and GFN-FF in a three-dimensional cell have it
analytically. A calculator for which the
stress costs extra is asked for it only where it is needed (`EvalRequest::need_stress`,
set by the variable-cell optimization): an ASE calculator is asked with `get_stress()`
before the energy and the forces, so that a program run through files computes all three
in one run, and Quantum ESPRESSO gets `tstress` in the input of those runs. From Python,
`EngineCalculator.evaluate_structure(structure, need_stress=True).stress`; an engine of
its own declares `compute(self, structure, hessian, stress=False)` (and, to give the energy
alone more cheaply, `gradient=True`, called with `gradient=False` for the energies of the
other states of surface hopping) and puts the stress in
`EngineResult.extra` (`stress_hartree_per_bohr3`, 3 x 3, or `stress_voigt_ev_per_a3`,
the six components of ASE). For a calculator without a stress
`pes::stress::stress_of` takes it from differences of the energy (twelve energies).
`pes::stress` converts to and from the six components of ASE (`xx, yy, zz, yz, xz, xy` in
eV/Angstrom^3) and gives `dE / dh` for the lattice vectors. From Python:
`_core.native_stress(name, symbols, positions_bohr, cell_bohr)`,
`_core.stress_to_ase_voigt`, `_core.stress_from_ase_voigt`.

## Variable cell (`optmain -vc`)

`-vc` optimizes the lattice vectors together with the atoms, with any method of `-opt`:

```text
optmain cu.xyz -os eam -vc -opt lbfgs                 # atoms and cell
optmain cu.xyz -os eam -vc -vc_pressure 20            # under 20 GPa: the enthalpy E + P V
optmain slab.xyz -os eam -vc                          # pbc="T T F": the two periodic vectors
optmain ts.xyz -os eam -vc -order 1 -fc 8 -opt rsirfo_bofill    # a saddle point
optmain cu.xyz -os eam -vc -vc_afir 200 a,b,c         # compress the cell (periodic AFIR)
```

The variables are those of Gubler, Krummenacher, Huber, and Goedecker (J. Comput. Phys. X
2023, 17, 100131): the atoms in quasi-Cartesian coordinates, `q_i = s_i h_0` (the
fractional coordinates `s_i` of the atom multiplied with the cell `h_0` of the start, so
that they are lengths and do not change when the lattice changes), and the lattice vectors
scaled to `A_k = w sqrt(N) a_k / |a_k0|`. `-vc_weight` sets `w` (default 2).

- The stress comes from the calculator (EMT, EAM, MEAM, Tersoff, Lennard-Jones with a
  cutoff have it analytically; any ASE calculator with a stress, for example
  `-os ase:ase.calculators.emt:EMT`, `-os gpaw` with plane waves, `-os espresso`) or from
  differences of the energy. The stress of a plane-wave program leaves out the change of
  the plane waves with the cell: with a low cutoff the cell that is found is not the one
  of lowest energy (GPAW, silicon: the stress and the slope of the energy differ by 2 %
  with 250 eV and 0.7 % with 400 eV; Quantum ESPRESSO, hydrogen with a hard
  pseudopotential: a factor of four with 30 Ry, 0.2 % with 120 Ry).
- Slabs and wires (`pbc="T T F"`, `"F F T"`): the two lattice vectors of a slab vary
  within their plane and the one of a wire along its line, as in Takagi et al. (Phys. Rev.
  B 2017, 95, 184110); the other vectors of the cell stay. A pressure needs three periodic
  directions.
- `-fc N` and `-order`: the Hessian in the variables of the atoms and the cell, with the
  translations and rotations of the whole structure taken out. Where the calculator and the
  bias potentials have analytic Hessians it is analytic: the block of the atoms from the
  Cartesian Hessian, and the columns of the lattice from the second derivatives along the
  strain of the cell (`domain::StrainHessian`: those of the energy in the strain, and those
  of the gradient; `opt::cell::VariableCell::lattice_columns`), which EMT, EAM, MEAM,
  Tersoff, the Lennard-Jones potential, AFIR, and the forces on the cell (`-vc_afir`) give.
  Where a part has a Cartesian Hessian but not those, the columns of the lattice come from
  differences of the gradient (two evaluations per lattice variable), and every column does
  without a Cartesian Hessian.
- Bias potentials (`-ma` and the others) act as usual; their share of the stress is their
  own where they give one (AFIR), from differences of their energy otherwise.
- Electronic states: `-es N` optimizes state `N` with its own stress (by differences of its
  energy where the calculator gives none). `-mf` combines two states in the variables of
  the cell: the enthalpy `E_k + P V` of every state and its gradient in the variables (from
  its energy, gradient, and stress) go into the model function as the energies and
  Cartesian gradients of the states do in a fixed cell, so that the cell feels the
  combined stress. The gradient projections (`-mf opt_mesx` for a crossing of two spin
  states, `-mf opt_meci` for a conical intersection) project the components of the lattice
  with those of the atoms (the difference gradient and the branching plane span all the
  variables, with the metric of the variables), and the penalty functions (`seam`,
  `conical`, `avoiding`) weigh the stresses of the states by their derivatives. `P V` is
  the same in both states, so the gap is that of the energies and the mean is the mean
  enthalpy. The log shows the energies of both states, their gap, and the norm of the
  difference of their gradients at every iteration, and the stress there is the mean of
  the two. The Hessian of two states comes from differences of the combined gradient. Not
  with `-vc`: `-projection_trust merit` (the steps are judged by the function that is
  minimized), the check of the branching plane at convergence (that of a fixed cell), and
  `-irc` after `-mf`. A crossing in a fixed periodic cell is the same `-mf` without `-vc`.
- `-vc_afir GAMMA DISTANCES` puts an artificial force on the cell: the AFIR function over
  distances between the origin and the tips of the lattice vectors (`a`, `b`, `c`) and
  between two tips (`ab`, `bc`, `ca`). A positive collision energy (kJ/mol) shortens them,
  a negative one lengthens them; ramps as for `-ma` (`0:300`). One distance per
  `-vc_afir` is the force on a pair of dummy atoms of M. Takagi et al., Phys. Rev. B
  2017, 95, 184110; several distances in
  one list are weighted as the atoms of two fragments are.
- The log shows the lattice vectors (Angstrom), the volume, the stress, and the pressure
  (atomic units, and GPa) at every iteration; the files of the run carry the cell in
  their comment lines (`Lattice="..."`). `BIAS ENERGY` is the function that is minimized:
  the energy with the bias potentials, the forces on the cell, and `P V`.
- Constraints (`-fix`, `-pc bond|fbond|angle|dihedral`, `-gfix`, `-uc`) are held in the
  variables (`opt::cell_constraints`): frozen atoms keep their fractional coordinates
  (their `q_i` are held), and distances, angles, dihedrals (minimum images), and `-uc`
  functions are functions of the structure the variables describe, whose gradient in the
  variables is mapped as that of the energy (the Cartesian gradient for the atoms, the
  derivative along the strain at fixed fractional coordinates for the lattice, analytic for
  the built-in functions). They are projected out of the gradient and the step and restored
  after every step, as for plain variables (frozen variables assigned, the others to their
  rounding floor, as below); a distance holds to 1e-12 Bohr while the cell relaxes, and the
  constrained optimum agrees with that of a stiff spring on the same
  distance (test `constraints_matrix_optmain`). With frozen atoms the translations of the
  atoms are no longer taken out of the Hessian (the rotations of the lattice, which carry the
  atoms with their fractional coordinates, still are); with a bias at a point in space
  neither is. Refused, with the reason: Cartesian components (`-pc x|y|z`), oriented groups
  (`-pc rot`), the fixed directions of `-pc eigvec` and `-pc atoms_pair`, `-uc` functions of
  `x()`, `y()`, `z()` (the lattice turns freely, so a point or direction in space has no
  meaning), and `-irc` after a constrained `-vc` (the IRC of the atoms and the cell has no
  constraints).

### Constraints on the cell

The cell itself can be held, in two spellings that are the same constraints: the dedicated
option `-vc_fix` is translated into the expressions of `-uc` below (`cli::constraints::
cell_fix_expressions`), so that `-vc_fix volume` and `-uc "volume()"` give bit-identical runs
(test `variable_cell_constraints`).

```text
optmain cu.xyz -os eam -vc -vc_fix volume             # constant volume: only the shape relaxes
optmain cu.xyz -os eam -vc -vc_fix shape              # constant shape: only the scale relaxes
optmain cu.xyz -os eam -vc -vc_fix a=3.70,gamma       # a at 3.70 Angstrom, gamma as in the input
optmain slab.xyz -os eam -vc -vc_fix c_vector,az,bz   # slab in a 3D cell: c and the plane kept
optmain cu.xyz -os eam -vc -uc "cell_a()/cell_b()"     # any function of the cell and the atoms
relaxedscan cu.xyz -os eam -vc -scan cell volume 40,52 -nsample 9    # energy-volume curve
```

| `-vc_fix` item | `-uc` expression | unit of `NAME=VALUE` |
|---|---|---|
| `a`, `b`, `c` | `cell_a()`, `cell_b()`, `cell_c()` (lengths) | Angstrom |
| `alpha`, `beta`, `gamma` | `cell_alpha()` (`b`, `c`), `cell_beta()` (`a`, `c`), `cell_gamma()` (`a`, `b`) | degree |
| `volume` | `volume()` | Angstrom^3 |
| `shape` | `cell_b()/cell_a()`, `cell_c()/cell_a()`, `cell_alpha()`, `cell_beta()`, `cell_gamma()` | (no value) |
| `a_vector`, `b_vector`, `c_vector` | `cell_ax()`, `cell_ay()`, `cell_az()`, ... (the lab-frame components) | (no value) |
| `ax`, `ay`, ..., `cz` | one component | Angstrom |

Without a value the item holds the value of the input cell. The expressions are in atomic
units (Bohr, radian, Bohr^3; `ang` and `deg` convert, `-uc "volume() = 1150*ang^3"`), and
they are functions of the language of `-ubias` (`pes::bias::expression`), so they combine
with the geometric functions of the atoms (`-uc "dist(1,2) / cell_c()"`) and are scan
targets of `relaxedscan` (`-scan cell NAME START,END` with the names and units of the table,
or `-scan expr "volume()" START,END` in atomic units).

- **Derivatives.** An expression that uses the cell is evaluated by `pes::bias::CellExpression`:
  forward-mode automatic differentiation in the coordinates of its atoms and the nine
  components of the strain together, so that the gradient at a fixed lattice, the stress
  (`sigma_ab = (1/V) dF/d eps_ab`), and with a Hessian the Cartesian Hessian and the second
  derivatives along the strain are exact. The stress is not made symmetric: a lab-frame
  component of a lattice vector depends on the orientation of the cell, and the antisymmetric
  part of its stress enters the gradient with respect to the lattice vectors
  (`opt::cell::lattice_gradient`, which is the gradient of the energy for a symmetric stress).
  The constraints are held in the variables of the cell as the other constraints of `-vc`
  (projected out of the gradient and the step, restored to their rounding floor after every
  step). With exact Hessians (`-fc`) the curvature of the constraints that give it (the
  functions of the cell) is subtracted from the Hessian, `H - sum_k lambda_k d2c_k`, the
  Hessian of the Lagrangian; the eigenvalues of the Hessian in the log are those on the
  constraint surface (the held directions taken out with the rigid motions).
- **Constant shape.** `shape` holds the two ratios of the lengths and the three angles, which
  determine the metric up to its scale: the gradients of these five functions are
  independent for any cell that is not degenerate (no angle near 0 or 180 degrees), and each
  is of the order of `1/|a|` per Bohr, as those of the lengths and angles are, so the
  constraint matrix is as well conditioned as that of the lattice parameters themselves.
  What is left is the isotropic scaling (and the positions of the atoms).
- **A lattice vector in space.** Its Cartesian components are held in the lab frame. The
  rotations of the lattice are then no symmetry of the constrained problem: they are not
  taken out of the Hessian (`opt::cell_constraints::pins_rotations`); the rotation about the
  held vector, which is still free, keeps the zero curvature it has on any surface, and the
  others are along the held directions, which the projection removes.
- **At convergence** the stresses conjugate to the free degrees of freedom of the cell
  vanish and those conjugate to the held ones need not: with constant volume the deviatoric
  stress vanishes and the pressure is minus the multiplier of the volume; with constant shape
  the pressure is the external one (`-vc_pressure`: the enthalpy is minimized on the
  constraint surface); with a length held only the force along that vector is left. The
  constrained optimum agrees with that of a stiff penalty on the same function (test
  `variable_cell_constraints`).
- **Combinations.** With the constraints of the atoms (`-fix`, `-pc`, `-gfix`, `-uc`), with
  `-vc_pressure`, `-vc_weight`, `-es`, the penalty functions of `-mf` (`seam`, `conical`,
  `avoiding`: near crossings with the cell held), `-order 1`, and `-fc`. The gradient
  projections of `-mf` (`opt_mesx`, `opt_meci`) with constraints under `-vc` are refused: the
  projection is formed in all the variables of the cell before the constraints are projected
  out, and its parts can cancel away from the seam (measured: `opt_mesx` with the length of
  `a` held stopped as converged with a gap of 2.4e-3 Hartree). An artificial force on a held length (`-vc_afir` on `a` with `-vc_fix a`) is
  taken up by the constraint (its multiplier); it is not refused, the length stays, and the
  force acts on the free part of the cell. `-irc` after a constrained `-vc` stays refused.
- **Refused, with the names.** Without `-vc` (`-vc_fix`, `-uc` of a function of the cell,
  `-scan cell`: in a fixed cell they cannot change); a set that is contradictory or
  redundant (a function whose gradient in the lattice variables is a combination of those
  before it: the volume with the three lengths and three angles, a length held twice, more
  functions than the cell has degrees of freedom); a set that leaves the cell no freedom
  apart from its rotation (`shape` with a length, the six lattice parameters, `c_vector` with
  `shape`), with the advice to drop `-vc`; in a slab or a wire a function of a lattice vector
  that is not a variable (the volume, `c`, the angles with `c`: only the periodic vectors
  change there); a value for `shape` or `*_vector`; `-scan cell` with `relax=off`.
- **Measured** (test `variable_cell_constraints`, 32 argon atoms with the Lennard-Jones
  potential, the largest residual at any point the optimizer asked for, 65 to 101 iterations):
  a length 7.1e-15 Bohr, an angle 0, the volume 2.0e-11 Bohr^3 (of 8.5e3), the shape 1.3e-15,
  a lattice vector 2.8e-17 Bohr, one component 0 (a component is linear in one variable).
  From the files (trajectory, final structure; test `constraints_matrix_optmain`): at most
  5.5e-12 Bohr^3 for the volume and 7.1e-15 for the others. The energy-volume curve of
  `-scan cell volume` (five points, 0.96 to 1.04 of the optimum) has its parabolic minimum at
  1219.67 Angstrom^3 against 1218.93 of the unconstrained `-vc` optimum (0.06 %), every point
  on its volume to 2.6e-11 Bohr^3 (test `constraints_matrix_relaxedscan`).

From Rust: `opt::cell::VariableCell` (the map between a structure and the variables, the
gradient of the enthalpy, the rigid modes), `opt::cell::CellForce`, and
`opt::cell::numerical_hessian`; the variables go to `opt::vector::VectorOptimizer`.

## Constraints and bias potentials in a run

**Kinds of `-pc`** (`-pc KIND ATOMS ...` holds the value of the input; `-pc manual KIND ATOMS
VALUE ...` the value given; atoms from 1):

| kind | atoms | value of `manual` |
|---|---|---|
| `bond` | two atoms | Angstrom |
| `fbond` | the atoms of two groups and the size of the first (`1,2,3,4,2`): the distance of their centroids | Angstrom |
| `angle` | three atoms, the vertex in the middle | degrees |
| `dihedral` | four atoms (IUPAC sign) | degrees |
| `oop` (2.5.0) | `c,a,b,d`: the angle of `a` above the plane of `b` and `d` around the centre `c`, the function `oop(c,a,b,d)` of `-uc` and of the bias potentials; targets beyond 80 degrees are refused (its derivatives grow without bound towards 90) | degrees |
| `improper` (2.5.0) | `i,j,k,l` with the centre `i`: the dihedral `i-j-k-l` (the improper angle of CHARMM), periodic in 360 degrees | degrees |
| `x`, `y`, `z` | one atom: its Cartesian component | Angstrom |
| `rot` | a group: its orientation (Eckart conditions with respect to the start) | none |
| `eigvec` | `n`: no motion along the `n`-th eigenvector of the first Hessian (from the lowest, zero ones skipped) | none |
| `atoms_pair` | two atoms: no relative motion along their line at the start | none |

- **Resolved once.** `optmain` resolves its constraints (`-fix`, `-pc`, `-gfix`, `-uc`) at
  the input structure: every target value, frozen position, and lab-frame direction is fixed
  there and every stage of the run holds the same values (the optimization and a restart of
  it, `-irc`, `-freq`, `-bias_derivatives`). Eigenvector constraints are resolved at the
  first Hessian of the optimization; `GeometryOptimizer::resolved_constraints` hands the
  resolved set to the stages that follow. A set that is already resolved (from another
  command) passes through unchanged.
- **Held to 1e-10.** A hard constraint holds the value of the input (or the `-pc manual`
  value) within 1e-10 Bohr or rad (`pes::constraint::GUARANTEE`) in every structure the
  optimizer hands out, and in practice to the rounding of double precision; restraints by
  bias potentials (`-kp` and the others) are harmonic and may deviate. A restore that cannot
  reach 1e-10 is an error naming the constraint and the residual, never accepted silently;
  the one exception is a ReSPer coordinate (`-scan resper`, computed through a superposition
  with a noise of about 1e-9), for which the run goes on with one warning line per
  constraint naming the residual reached and the bound, and the largest residual at the end
  of the run. After every step (its trust-radius cap, back-transformation from `-coord`, and
  the superposition on the previous structure, in that order) `ConstraintSet::restore` is
  the last change of the structure: oriented groups are turned back rigidly, frozen atoms
  and Cartesian components (`-fix`, `-pc x|y|z`) are assigned, bit-identical to their
  targets and left out of the Newton steps (their columns of the Jacobian are zero), and the
  other constraints are solved together by Newton steps until every residual is at its
  floor `4 eps (sum_i |dc/dx_i| |x_i| + |c|)` (`eps` the machine epsilon: the rounding of the
  coordinates a step writes and of the evaluation of `c`; about 1e-13 Bohr for a distance
  with coordinates of 10 Bohr, a few 1e-14 rad for an angle or a dihedral). Near the floor
  a step that no longer decreases the largest residual (in units of its floor) ends the
  restore once every residual is below 1e-10. A user function (`-uc`, Python, Rust terms)
  whose value repeats only to a larger noise has its noise measured once at the start (six
  displacements of 1e-9 Bohr against the first-order prediction) and twice that as its
  floor; the log has one line naming it and the floor (a floor above 1e-10 means an error at
  the first restore, except for ReSPer coordinates). Measured (13 argon atoms, ten constraints of every kind,
  test `constraints_floor`): every structure of RS-I-RFO, FIRE, `-coord dic`, and a periodic
  cell within 2.2e-14 of the targets (before: up to 9.9e-11, the old tolerance 1e-10); a
  restore from a displacement of 0.05 Bohr per coordinate takes 3 Newton steps and about
  0.2 ms (before: 0.74 ms, the Hessians of the constraints were computed at every step;
  now one evaluation of each function per step, without its Hessian).
- **Precision of the files.** Every structure file (the trajectories, the path files of
  chains, the final structures, the structures of `confsearch`, `orientsearch`,
  `relaxedscan`, and `ieipmain`, the IRC paths and ends, the Gaussian input of `io`) prints
  12 decimals of Angstrom (a rounding of up to 9.4e-13 Bohr per coordinate: a distance or an
  angle recomputed from a file agrees to a few 1e-12), and the lattice of extended xyz files
  15 decimals (5e-16 Angstrom; 12 would move the volume of a cell of 10^4 Bohr^3 by about
  1e-9 Bohr^3), so that the guarantee of 1e-10 holds for the values recomputed from the
  files as well (tests `constraints_matrix_*`). Files written with fewer decimals are read as
  before. The values in memory (the results of the API) are those of the restore.
- **A tolerance of its own.** `-uc "EXPR; tolerance = T"` holds one user-defined function to
  `T` instead of 1e-10 (a function computed through an inner problem whose noise is above
  the guarantee); the log says so once at the start, a restore that cannot reach `T` is an
  error naming the function, and without it a function noisier than 1e-10 stays an error.
  From Rust: `ConstraintFunction::tolerance`, and `ConstraintFunction::warns_only` for the
  functions whose residual above the bound is a warning only (the ReSPer coordinates set it;
  it used to be recognised by the name of the term).
- **`-gfix ATOMS ...`**: for every group, the distances between its atoms are held as
  `-pc bond` holds one (projection of the gradient and the Hessian, restore after every step).
  MultiOptPy parses it in nebmain and ieipmain only and does not use it; here it is also an
  option of `optmain` and of the commands built on it (`ircmain`, `freqmain`, `confsearch`,
  `relaxedscan`, `orientsearch`), so that the follow-up optimizations of a chain keep it.
- **Rigid-body motion.** The optimizer recentres and superposes every structure and takes
  the rigid modes out of its steps only where the surface does not see them: the calculator
  is invariant and so is every bias potential (`pes::term::frame_invariant`). A bias at a
  point or along a direction in space (`-vpp`, `-wwp`, `-vpwp`, `-fp`, `-nrp`, `-ubias` with
  `x()`, `y()`, `z()`) keeps the structure in the lab frame; constraints that pin the frame
  do the same. An optimizer created to remove rigid motion refuses a term that depends on
  the frame, with its name. Constraints that pin the frame need coordinates with a position
  and orientation (`cart`, `tric`): `-coord dic` with `-fix` is refused (the projection of a
  frozen atom in internal coordinates takes away its internal motions and the run stalls).
- **Bias Hessians.** The trust radius compares the change of the energy with the prediction
  of the model of the step, so the Hessian of the bias potentials is part of the prediction
  (argon trimer, a spring of 0.5 Hartree/Bohr^2, exact Hessians: the ratios of the first four steps were 0.64, 0.52, 0.62, 0.66 without it and are 1.000, 1.000, 0.96, 0.81 with it; test
  `optmain_constraint_bias_defects`). The Hessians of the terms are computed only where a
  method or an enhancer reads them (the methods with a Hessian, GPMin, TRIM) or the iteration
  asks for a Hessian anyway; FIRE, the gradient methods, and L-BFGS do without (FIRE on 27
  argon atoms with six bias terms, unoptimized test build: 124 ms per iteration with the term
  Hessians, 18.7 ms without; the trajectories agree to rounding, the gradients of the terms
  from dual instead of hyper-dual numbers).
- **Stationary points** keep two consistent pairs: the energy and gradient of the
  calculator alone (`StationaryPoint::energy`, `raw_gradient`) and of the surface that was
  optimized (`biased_energy`, `gradient`, the one that vanishes).
- **Criteria.** `-tcc` and `-lcc` together are refused. With `-pc` the displacement
  thresholds are four times larger (not with `-lcc`), as in MultiOptPy; the force thresholds
  are those of the criteria.

## How the hard constraints are kept (`-constraint_method`, 2.5.0)

Two ways of keeping the hard constraints (`-fix`, `-pc`, `-gfix`, `-uc`, `-vc_fix`) within the
steps; the restore after every step (above) is the same for both.

- **`projection`** (the default up to 2.4.1): the gradient and the Hessian are projected onto the surface
  of the constraints, `P g` and `P (H - C) P` with `C = sum_k lambda_k d2c_k` (the Hessian of
  the Lagrangian), and a stiffness `s Q Q^T` across it (`s` a hundred times the largest
  diagonal element), so that no step goes across.
- **`nullspace`** (the default from 2.5.0): the steps of the methods with a Hessian are taken in an orthonormal basis
  `Z` of the null space of the constraint gradients, the rigid motions of the structure (all
  six, five for a linear molecule; the three translations in a periodic cell; with
  constraints that pin the frame, also in a periodic cell, only the rigid motions that keep
  them, such as the rotations about a frozen atom), and, in a
  search for a crossing point by gradient projection, the branching plane: the reduced
  gradient `Z^T g` and Hessian `Z^T (H - C) Z` (no stiffness), and the step `Z t`. The basis
  is built anew at every structure: frozen atoms and fixed components are dropped by their
  index, the other directions go through a singular value decomposition with the relative
  rank tolerance 1e-8 (`math::null_space`); the log says once how many coordinates are free,
  how many directions are independent and how many redundant, and notes two directions that
  are nearly parallel (a singular value below 1e-3 of the largest). Where the constraints (with
  the rigid motions and a seam) leave nothing free, no step is taken within the null space, as
  the projection takes none; a crossing search still closes its gap.

**With a variable cell** (`-vc`) the default is the projection;
`-constraint_method nullspace` given explicitly takes the steps in the null space of the
constraints in the joint variables of the atoms and the cell (new in 2.6.0): frozen atoms,
held distances and angles, and the held lengths, angles, volume or shape of `-vc_fix`, with
the translations of the atoms and the rotations of the lattice left out as well. Both hold
the constraints exactly; where several minima lie close to each other they may end in different
ones.

**Where the null space does not apply** (`mnewton_<updater>`, `hisd` and `ggad` at an order, a
search for a crossing point in other than Cartesian coordinates) the
default keeps the constraints by projection, and the log says so once ("The constraints are
kept by projection: the null-space method (the default) does not apply here (...)");
`-constraint_method nullspace` given explicitly is refused there with the reason. In a run
without hard constraints the method matters in one case: a search for a crossing point
(`-mf opt_meci`, `opt_mesx`) in Cartesian coordinates steps within the
seam and closes the gap by a Newton step, as described for constraints below (the default from
2.6.0; `-constraint_method projection` follows the projected gradient as earlier versions did, and
the log says so where the null space does not apply).

Gradients of the crossing of the singlet and the triplet with the built-in g-xTB
(`-os gxtb -mf opt_mesx 0 3 -ns 200`), from distorted structures; the energies agree to
2e-4 Hartree or better:

| Molecule | projected gradient | null space | projected gradient, `-fc 1` | null space, `-fc 1` |
|---|---|---|---|---|
| CH2 | 16 | 10 | 34 | 8 |
| HNO | 38 | 22 | 20 | 22 |
| H2CO | 254 | 60 | 208 | 126 |
| H2CS | 308 | 64 | 246 | 140 |
| C2H4 | 36 | 20 | 16 | 16 |
| O3 | 60 | 42 | 56 | 80 |
| acrolein | 310 | 222 | 216 | 124 |

Which methods take it: RS-I-RFO (all updaters, the `_block` methods), RS-P-RFO, P-RFO,
`newton_<updater>` and the multi-fidelity RS-I-RFO step in the null space; methods without a
Hessian (FIRE, the gradient methods, L-BFGS, CG, GPMin, ...) take the same steps as with the
projection, which the log says once; `mnewton_<updater>` (a Hessian of its own across steps,
in coordinates that the basis changes at every step) and `hisd` and `ggad` at a saddle order
(directions followed from step to step in the full coordinates) refuse it with the reason. The HiSD that continues a mode kill (`-modekill_method hisd`) takes the full
coordinates, with the same steps as with the projection.
The enhancers of a step see the full coordinates. Mode following (`-follow`,
`rsirfo_<updater>:davidson`) compares the modes in the full coordinates.

In exact arithmetic the projection with its stiffness and the null space give the same steps
of RS-I-RFO; the difference is the condition of the problem (no stiffness of `1e2` times the
largest curvature in the Hessian, no modes of it in the eigenvalue problems) and its size
(`d` instead of `n` coordinates).

The other commands:

- **`ircmain`, `optmain -irc`**: the steps of LQA are taken within the null space of the
  constraints (mass-weighted). HPC takes the same steps with both methods (its predictor with
  the stiff Hessian, its corrector on the interpolant within the constraints; [IRC](irc.md)). The minimizations on hyperspheres of GS2 and of
  the correction of the first step take their Newton steps in one basis of the complement of
  the radius and the constraint normals together, and the gradient that ends them is the one
  within both. Mode kill, the final approach, the limit of the bend of the path, and the
  couplings of the curvature of the path take the Hessian within the null space
  (`Z Z^T H Z Z^T`: the directions across the constraints have no curvature instead of the
  stiffness). The free rigid motions stay as with the projection (zero modes of the projected
  Hessians).
- **`freqmain`, `optmain -freq`, the vibrational analyses of the workflows**: the Hessian of
  the Lagrangian is diagonalized within the null space of the constraints and of the rigid
  motions (`vib::transverse_modes`), so that only the vibrations within the constraints are
  listed, without modes of zero for the directions taken out. The wavenumbers are those of the
  projection (test `null_space_constraints`); for fixed atoms they agree with the partial
  Hessian of the other atoms in the frame of the fixed ones (`-partial_hessian frozen`), which
  has one more mode, the rotation about the line of two fixed atoms. Without constraints the
  option changes nothing there.
- **`nebmain`, `ieipmain`**: the chains keep their constraints by projection (their relaxation
  takes no step with a Hessian); the optimizations that follow them take the method. `mdmain`
  is not changed by it. The log says so.
- **Workflows**: `constraint_method` is a key of `shared_settings` and of every step of
  `run_mapper` and `run_autots` (`settings_mapper.md`, `settings_autots.md`); the IRCs of the
  mapper take that of its minimizations.
- **Python**: `Optimizer(..., constraint_method="nullspace")`,
  `irc_path(..., constraint_method="nullspace")`.

### Crossing points within constraints

A search for a crossing point by gradient projection (`-mf opt_mesx`, `opt_mesx_2`, `opt_meci`)
minimizes the mean energy of the two states within the seam. The pseudo-gradient of the
combiner, `G = 2 dE x1 + P_b g_m` (`x1` the unit difference gradient, `P_b` the projection
that removes the branching plane, `g_m` the mean gradient), was projected onto the constraints
afterwards, `P_c G`. Where `x1` is not orthogonal to the constraint gradients the two
projections do not commute: `P_c P_b g_m` has a part along `P_c x1`, which the gap term can
cancel, and `P_c G` vanished at points that are no crossing. With both methods the gradient
within the constraints is now

`G_c = 2 dE P_c x1 + P_cb g_m`,

with `P_cb` the projection that removes the constraint gradients and the branching plane
together: both terms lie within the constraints and are orthogonal to each other, so `G_c`
vanishes only where the gap is closed and the mean energy is stationary within the seam and
the constraints. The multipliers of the constraints in the Hessian are those of the fit of
`g_m` by the branching plane and the constraint gradients together. The null-space method
takes the step within the seam in the combined basis and closes the gap by a Newton step along
`x1` taken into the null space of the constraints (`-dE / (|g_1 - g_2| |P x1|^2) P x1`), and
judges the convergence by the mean gradient within the seam and the constraints and by the gap
(`2 dE` along that direction); it takes Cartesian coordinates. A difference gradient that lies
along the constraints (less than 1e-6 of it within them) leaves no way to the seam: an error;
below a tenth, a note.

Earlier work on second-order searches of crossing points and on constrained optimization, which
this implementation did not take equations or code from: a reduced-restricted-quasi-Newton-Raphson
method for energy crossing points (J. M. Anglada, J. M. Bofill, J. Comput. Chem. 1997, 18, 992,
doi:10.1002/(sici)1096-987x(199706)18:8<992::aid-jcc3>3.0.co;2-l), algorithms for optimizing and
linking conical intersection points (F. Sicilia, L. Blancafort, M. J. Bearpark, M. A. Robb, J.
Chem. Theory Comput. 2008, 4, 257, doi:10.1021/ct7002435), and tools for constrained geometry
optimizations (L. De Vico, M. Olivucci, R. Lindh, J. Chem. Theory Comput. 2005, 1, 1029,
doi:10.1021/ct0500949).

## Maps of a run and modes of its iterations (`-cmds`, `-pca`, `-km`)

`-cmds` and `-pca` draw the structures of all iterations of a run in two dimensions when
it ends, colored by the energy (and by the energy with the bias potentials) relative to
the first structure; `-km` examines at every iteration how the last ten moved.

- `-cmds`: classical multidimensional scaling (W. S. Torgerson, Psychometrika 1952, 17, 401;
  J. C. Gower, Biometrika 1966, 53, 325). The distance of two structures is
  `sqrt(sum_i m_i |r_i - r'_i|^2)` after the mass-weighted superposition of one on the
  other (Angstrom amu^(1/2)); the structures are placed in a plane whose distances come as
  close to these as a plane allows (the picture of a reaction path of Tsutsumi, Ono, and
  Taketsugu, Chem. Commun. 2021, 57, 11734). `cmds_analysis_result.csv` has the two
  coordinates and the energies of every structure, headed by the shares of the two
  coordinates and by the "dimensional reproducibility" (1 when the distances are those of
  points in a Euclidean space); `cmds_result_visualization_energy` and `_bias_energy` are
  the figures.
- `-pca`: principal components (K. Pearson, Philos. Mag. 1901, 2, 559; H. Hotelling, J. Educ.
  Psychol. 1933, 24, 417) of three sets of variables: mass-weighted Cartesian
  coordinates after superposition on the first structure, all interatomic distances, and a
  chain of distances, angles, and dihedral angles in the order of the atoms (standardized,
  since it mixes lengths and angles). For each set, `pca_analysis_result.log`
  (`_redundant.log`, `_z_matrix.log`) lists the components with the entry of every
  variable, the same name with `.csv` has the structures along the first two components,
  and `pca_result_visualization_*` are the figures.
- `-km`: extended dynamic mode decomposition (P. J. Schmid, J. Fluid Mech. 2010, 656, 5;
  M. O. Williams, I. G. Kevrekidis, C. W. Rowley, J. Nonlinear Sci. 2015, 25, 1307) of the last eleven iterations (coordinates,
  their squares, interatomic distances, and gradient as observables). The eigenvalues say
  how the optimization moves: a modulus below 1 decays, a negative real part alternates in
  sign from step to step, an imaginary part rotates. `koopman_analysis/koopman_eigs.csv`
  has them for every iteration, `koopman_modes.log` the modes with a line on what each
  eigenvalue means, `koopman_mode_anim_<k>.xyz` the latest structure moved along mode `k`,
  and `coordinates.csv` the coordinates and gradients of all iterations.

Every figure is written as a PNG and as an SVG; the PNG of mopt-rs has no lettering, so
the numbers of the axes and of the color bar are in the SVG (and in the `.csv`). A run of
fewer than three structures has no map. These options belong to an ordinary optimization;
`-vc`, `-mf bitss`, and plain variables do not take them.

In Python the parts are `mopt_rs._core.structure_distances`, `classical_mds`,
`path_variables`, `principal_components`, `koopman_observables`, and `dynamic_modes`. From
Rust: `analysis::path_map`, `analysis::koopman`.

## References

- Rational function steps (`rfo`, `rsirfo`, `rsprfo`, `prfo`): A. Banerjee, N. Adams, J.
  Simons, R. Shepard, *J. Phys. Chem.* 1985, 89, 52, doi:10.1021/j100247a015; J. Baker, *J.
  Comput. Chem.* 1986, 7, 385, doi:10.1002/jcc.540070402; the refinement of the lowest modes
  and the trust radius `:sella`: E. D. Hermes, K. Sargsyan, H. N. Najm, J. Zádor, *J. Chem.
  Theory Comput.* 2019, 15, 6536, doi:10.1021/acs.jctc.9b00869, and 2022, 18, 6974,
  doi:10.1021/acs.jctc.2c00395.
- `ccqn`: Y. Wu, H. Wang, *J. Chem. Theory Comput.* 2025, 21, 9054,
  doi:10.1021/acs.jctc.5c01015.
- `dimer`: G. Henkelman, H. Jónsson, *J. Chem. Phys.* 1999, 111, 7010, doi:10.1063/1.480097;
  A. Heyden, A. T. Bell, F. J. Keil, *J. Chem. Phys.* 2005, 123, 224101,
  doi:10.1063/1.2104507; J. Kästner, P. Sherwood, *J. Chem. Phys.* 2008, 128, 014106,
  doi:10.1063/1.2815812; the Lanczos method in saddle searches: R. Malek, N. Mousseau,
  *Phys. Rev. E* 2000, 62, 7723, doi:10.1103/PhysRevE.62.7723.
- `hisd`: J. Yin, L. Zhang, P. Zhang, *SIAM J. Sci. Comput.* 2019, 41, A3576,
  doi:10.1137/19M1253356; the lengths of its steps: J. Barzilai, J. M. Borwein, *IMA J. Numer.
  Anal.* 1988, 8, 141, doi:10.1093/imanum/8.1.141.
- `lbfgs`: J. Nocedal, *Math. Comput.* 1980, 35, 773, doi:10.1090/S0025-5718-1980-0572855-7;
  D. C. Liu, J. Nocedal, *Math. Program.* 1989, 45, 503, doi:10.1007/BF01589116.
- Conjugate gradients (`cg` and its forms): M. R. Hestenes, E. Stiefel, *J. Res. Natl. Bur.
  Stand.* 1952, 49, 409, doi:10.6028/jres.049.044; R. Fletcher, C. M. Reeves, *Comput. J.*
  1964, 7, 149, doi:10.1093/comjnl/7.2.149; Y. H. Dai, Y. Yuan, *SIAM J. Optim.* 1999, 10,
  177, doi:10.1137/S1052623497318992; J. C. Gilbert, J. Nocedal, *SIAM J. Optim.* 1992, 2, 21,
  doi:10.1137/0802003.
- `fire`: E. Bitzek, P. Koskinen, F. Gähler, M. Moseler, P. Gumbsch, *Phys. Rev. Lett.* 2006,
  97, 170201, doi:10.1103/PhysRevLett.97.170201; `fire2`: J. Guénolé et al., *Comput. Mater.
  Sci.* 2020, 175, 109584, doi:10.1016/j.commatsci.2020.109584; `abc_fire`: S. Echeverri
  Restrepo, P. Andric, *Comput. Mater. Sci.* 2023, 218, 111978,
  doi:10.1016/j.commatsci.2022.111978.
- `gpmin`: E. Garijo del Río, J. J. Mortensen, K. W. Jacobsen, *Phys. Rev. B* 2019, 100,
  104103, doi:10.1103/PhysRevB.100.104103; A. Denzel, J. Kästner, *J. Chem. Theory Comput.*
  2018, 14, 5777, doi:10.1021/acs.jctc.8b00708.
- First-order methods with adaptive rates: D. P. Kingma, J. Ba, arXiv:1412.6980 (`adam`); J.
  Zhuang et al., arXiv:2010.07468 (`adabelief`); L. Liu et al., arXiv:1908.03265 (`radam`); K.
  Mishchenko, A. Defazio, arXiv:2306.06101 (`prodigy`).
- Variable cell (`-vc`): M. Gubler, M. Krummenacher, H. Huber, S. Goedecker, *J. Comput. Phys.
  X* 2023, 17, 100131, doi:10.1016/j.jcpx.2023.100131.
- Maps and modes of a run: W. S. Torgerson, *Psychometrika* 1952, 17, 401,
  doi:10.1007/BF02288916 (`-cmds`); K. Pearson, *Philos. Mag.* 1901, 2, 559,
  doi:10.1080/14786440109462720 (`-pca`); M. O. Williams, I. G. Kevrekidis, C. W. Rowley, *J.
  Nonlinear Sci.* 2015, 25, 1307, doi:10.1007/s00332-015-9258-5 (`-km`).
