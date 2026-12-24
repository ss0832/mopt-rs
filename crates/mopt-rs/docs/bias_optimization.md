# Optimization of the constants of bias potentials (`run_biasopt`)

`run_biasopt` treats the constants of bias potentials as the parameters of a model and works
on them in three stages that each run on their own:

| Stage | Question | Input | Result |
|---|---|---|---|
| `learn` | which constants make the model reproduce the data of a chemical species? | `training` | `species_parameters.csv`, one row per species |
| `optimize` | which constants make an objective smallest (a barrier, a selectivity)? | `objective` | `biasopt_parameters.csv` |
| `match` | which species is nearest to a set of constants? | `match` | `species_ranking.csv` |

```bash
run_biasopt settings.json --stage learn      # only the species
run_biasopt settings.json --stage optimize   # only the objective
run_biasopt settings.json --stage match      # only the ranking
run_biasopt settings.json --stage evaluate   # the quantities and derivatives at the start
run_biasopt settings.json                    # the stages the settings have sections for
```

A stage does not need the others. `match` takes a table and a point from anywhere (a file
written by hand included); when run after the others in one call (`--stage all`, the
default), it takes the table of `learn` and the parameters of `optimize` where its own are
not given. `-o DIR` names the directory of the results (`biasopt_result`).

MultiOptPy: no counterpart (new in mopt-rs 2.2.0).

## The model

The model is a surface (any calculator of `optmain`) with bias potentials, and a set of
stationary points of that surface: minima and transition states, each started from a
structure file. The constants that are parameters are written as placeholders in the bias
options:

```json
{
  "optmain": ["-os", "gfn1xtb", "-tcc"],
  "structures": {
    "reactant": "reactant.xyz",
    "ts": {"file": "ts_guess.xyz", "saddle_order": 1, "optmain": ["-fc", "5"]}
  },
  "bias": ["-cp", "{well}", "{distance}", "{angle}", "1", "2,3,4", "5,6",
           "-kp", "{k}", "{r}", "7,8", "-kp", "{k}", "{r}", "7,9"],
  "parameters": {
    "well":     {"value": 1.0, "lower": 0.1, "upper": 10.0},
    "distance": {"value": 1.0, "fixed": true},
    "angle":    {"value": 100, "lower": 60, "upper": 170},
    "k":        {"value": 0.1, "fixed": true},
    "r":        {"value": 2.5, "lower": 2.2, "upper": 2.9}
  },
  "objective": "E_ts - E_reactant"
}
```

| Key | Content |
|---|---|
| `title` | what is computed, e.g. the reaction: the heading of the page `biasopt_report.html` |
| `optmain` | options of every optimization (the calculator, the convergence, the state) |
| `structures` | name to a file, or to `{"file", "optmain" (further options), "saddle_order"}`; `saddle_order` 1 is a transition state (`-order 1` is added). `"fixed": true`: the structure as it is, without an optimization |
| `bias` | the bias options as on the command line, with placeholders |
| `parameters` | name to a number (free, without a range) or to `{"value", "lower", "upper", "fixed"}` |
| `measures` | name to `{"structure", "expression"}`: a geometric expression of the grammar of `-ubias` on the optimized structure |
| `kinetics` | `{"temperature", "time", "start", "solver", "steps": [{"ts", "between": [a, b]}]}`: the network of the stationary points |
| `free_energy` | `true`: the Gibbs free energies `G_<name>` are quantities, and the kinetic network uses them in place of the energies |
| `free_energy_third_derivatives` | `"auto"` (default): the third derivatives of the surface in the derivative of `G` where the calculator has them analytically; `true`: always (a calculator without them is refused); `false`: never (derivation 5) |
| `objective`, `inequalities` | expressions of the quantities below; every inequality is `c <= 0` |
| `optimizer` | `max_evaluations` (60), `mu`, `shrink` (0.2), `mu_min` (1e-7), `tolerance` (1e-6), `max_step` (0.3), `max_displacement` (0.5 Angstrom), `domain` (none: the table of species whose part of the parameter space the parameters stay in) |
| `training` | species to `{"targets": [{"expression", "value", "weight"}], "start": {parameter: value}}` |
| `match` | `{"table", "point" or "point_file", "distance", "scaling", "weights", "rows", "permute_rows"}` |

**Parameters that move alone and parameters that move together.** A placeholder is `{name}`
or `{factor*name}`. A parameter that stands in one place moves that constant alone. The same
parameter in several places moves them as a group: with one value (`{r}` in both `-kp`
above), or in a fixed ratio (`{2*k}` next to `{k}`). A parameter with `"fixed": true` keeps
its value and is listed in the results. Names are letters, digits, and `_`, from a letter on.
The bias options are the same for every stationary point: the bias is part of the surface.

**Coupling terms and potentials of the user.** The named parameters of an expression of
[`-ubias`](bias_potentials.md) are constants like any other, so a bias the user designs can
be fitted and optimized: `"-ubias", "kc*(dist(1,2)-r1*ang)*(dist(2,3)-r2*ang)", "kc={kc}",
"r1=1.52", "r2={r2}"` moves the coupling constant of two stretches and one of its reference
lengths. This is the way from a harmonic representation of a species (force constants and
equilibrium values) to anharmonic and coupled ones. The machinery does not depend on the
number of constants: a bias may have tens or hundreds of them (the cost of the derivatives
of a bias grows with the number of its constants times the number of its coordinates), which
leaves room for a potential with many constants.

At given parameters every stationary point is re-optimized with `optmain` (from its
structure at the last accepted parameters, moved along `dx*/dp` to the new parameters when
that is a move below 0.3 Angstrom), and the exact derivatives of
[`-bias_derivatives`](bias_potentials.md) are taken there. A constant that the energy has no
exact derivative in (an exponent, a constant of `-smp`) cannot be a
free parameter; the run says which and why.

**The same stationary points throughout.** The model is a function of the parameters only
while each stationary point stays the point it was. Two checks refuse an evaluation that
left it, and the optimizer then shortens its step:

- the number of negative curvatures is no longer the `saddle_order` (a transition state that
  became a minimum; a minimum that became a saddle point is first optimized once more with
  `-modekill`, which leaves it along the negative curvature);
- the optimization ended more than `optimizer.max_displacement` (0.5 Angstrom, the largest
  atom after the best superposition) from the structure at the last accepted parameters: it
  ran into another minimum or saddle point (a bond that broke, a ligand that moved to
  another site). In the palladium example this happens when the Bi-Cl restraint is driven
  far: BiCl3 leaves the metal for the bromide, a lower minimum that is not the complex of
  the model.

A refused evaluation is a line of `biasopt_trials.csv` with its reason. The ranges of the
parameters should be those in which the model is meant to hold; the checks keep a run from
leaving it silently, they do not make the model valid outside it.

## The quantities and their derivatives

| Quantity | What | Derivatives in the parameters |
|---|---|---|
| `E_<name>` | energy with the bias of stationary point `<name>` (Hartree) | gradient `dE/dp` and Hessian `d^2 E / dp dp' + dg/dp . dx*/dp'`, both exact |
| `E0_<name>` | its energy without the bias | gradient `g0 . dx*/dp`, exact |
| `G_<name>` (with `"free_energy": true`) | its Gibbs free energy on the surface with the bias: the thermochemistry of `optmain -freq` (rigid rotor, harmonic oscillators, the treatment of `-freq_corr`, at `-temp` and `-press` of `optmain`) | gradient: `dE/dp`, the rotation, and the change of the curvatures by the bias at the fixed structure, exact; the change of the curvatures through the moving structure (third derivatives of the surface) where the calculator has them analytically (`"free_energy_third_derivatives"`, by default `"auto"`), see derivation 5; the symmetry number, rotor, and number of vibrations of the first evaluation are kept |
| a measure | a geometric expression of the optimized structure (`dist(1,2)/ang`) | gradient `grad m . dx*/dp`, exact |
| `pop_<name>` | population of minimum `<name>` at `kinetics.time`, started in `kinetics.start` | gradient: `dp/dE` of every minimum and transition state ([kinetics](kinetics.md), forward mode through the solver) times `dE/dp` |
| a parameter | its value | exact |

`dx*/dp = -H^+ dg/dp` is the response of the stationary point (`H`: the Hessian of the whole
surface there). The derivatives of the bias energy, of its gradient, and the second
derivatives in the parameters come from automatic differentiation over the positions and the
constants together; nothing is a finite difference. The kinetic network uses the energies
with the bias (the surface of the model) in the rate theory `eyring` with the electronic
energies; `kinetics.solver` is `expm` (default), `rcmc`, `propagate`, or `steady`. A
population of `rcmc` is the snapshot after the last step of the contraction whose reference
time does not exceed `kinetics.time` ([kinetics](kinetics.md)); the reference times move with
the rates, so a population jumps where one crosses that time, and its gradient says nothing
about the jump. The run warns when populations of `rcmc` enter an objective, an inequality,
or a target. `expm` is smooth in the parameters, `propagate` to within its tolerance (1e-8).

### Model ligands (experimental)

With the built-in g-xTB the parameters can be those of model atoms (`"caps"`) and soft bodies
(`-softbody`) that stand for the substituents of a ligand, and `"model_ligand"` in the place of
`training` finds them for real ligands. See [model_ligands.md](model_ligands.md).

## Objectives

An objective is an expression of the quantities, in the grammar of
[`-ubias`](bias_potentials.md) without geometry (numbers, `+ - * / ^`, `exp`, `ln`, `sqrt`,
`abs`, `min`, `max`, the unit factors `kcalmol`, `kjmol`, `ev`, `ang`, `deg`):

| Aim | Objective |
|---|---|
| a low barrier | `E_ts - E_reactant` |
| a barrier of 15 kcal/mol | `(E_ts - E_reactant - 15*kcalmol)^2` |
| a barrier of the system itself (the bias as a perturbation) | `E0_ts - E0_reactant` |
| a reaction energy and a barrier together | `(E_ts - E_r - 12*kcalmol)^2 + 0.5*(E_p - E_r + 5*kcalmol)^2` |
| a selectivity between two transition states | `E_ts_a - E_ts_b` |
| a ratio of populations of 10 | `(ln(pop_a / pop_b) - ln(10))^2` |
| a yield at a time | `-pop_product` |

Its derivatives follow by the chain rule: the expression is differentiated in the quantities
exactly (hyper-dual numbers), `df/dp = sum_a df/dQ_a dQ_a/dp`, and
`d^2 f / dp dp' = sum_ab d^2 f / dQ_a dQ_b dQ_a/dp dQ_b/dp' + sum_a df/dQ_a d^2 Q_a / dp dp'`.
The Hessian is exact when every quantity the expression uses has its second derivatives
(the energies with the bias and the parameters themselves); the steps are then Newton steps.
With `E0_`, a measure, or a population the gradient is exact and the Hessian is built from
the gradients (BFGS).

**Ranges by barrier functions.** The parameters stay strictly inside `lower < p < upper`,
and every inequality stays satisfied, through logarithmic barriers:

`phi_mu(p) = f(p) - mu sum_k [ln(p_k - lower_k) + ln(upper_k - p_k)] - mu sum_i ln(-c_i(p))`

is minimized for a decreasing `mu` (`mu` times `shrink` whenever the scaled gradient of
`phi_mu` is below `mu`), down to `mu_min` (A. V. Fiacco, G. P. McCormick, Nonlinear
Programming: Sequential Unconstrained Minimization Techniques, Wiley, 1968). A step goes at
most the fraction 0.995 of the way to a bound and at most `max_step` of the range of a
parameter, and is halved until `phi_mu` decreases; a trial at which a stationary point is
lost counts as a failed trial. The first `mu`, unless given, is one hundredth of the largest
component of the first gradient times the smallest distance of the start from a bound. A
parameter without a range has no barrier, and the log warns of it. An inequality must hold
strictly at the start.

A range per parameter still lets combinations through that no species has. With
`"optimizer": {"domain": "species_parameters.csv"}` (or `{"table": FILE, "margin": 0.1}`) the species
of a table give the barriers: a range for every free parameter that has none (the values of the
species, wider by `margin`; a parameter that is never negative stays so), and one inequality for
all of them together,

`c(p) = (p - m)^T C^-1 (p - m) / L^2 - 1 <= 0`,

with the mean `m` and the covariance `C` of the species and `L` the distance of the farthest one,
wider by `margin` (eigenvalues of the correlation matrix below 0.01 are set to 0.01). It is looked
at before the model is evaluated, so no optimization is spent outside. Its metric is also the
first approximation of the Hessian, which takes out the different scales of the parameters. Without `domain` the search
is free within the ranges. When the result lies at an end of a range or at the edge of the
domain, the log and the page say that the barriers hold it and not the objective. They also say
when two of the stationary points have become one structure: a transition state that ran into its
minimum is a barrier that has vanished, and lower values of the objective mean nothing.

**Watching a run.** A minimization can take hours when every evaluation is a set of
quantum-chemical optimizations, so what it does is written as it goes:

| File | Content | Written |
|---|---|---|
| `biasopt_report.html` | the objective (and its logarithm), the barrier weight and the gradient, every free parameter with its range, the energies of the stationary points against the first point, the populations, the measures, what the names mean, the recommendation (`match`), warnings, and a table of the accepted points; open it in a browser and reload it | at every accepted point |
| `biasopt_history.csv` | the accepted points: evaluations, barrier weight, objective, largest inequality, gradient, whether the step had the exact Hessian, the free parameters, and every quantity | at every accepted point |
| `biasopt_trials.csv` | every evaluation of the model, the rejected trials included, and for one that failed the reason (a stationary point that did not converge or changed its character) | at every evaluation |
| `path_<name>.xyz` | the stationary point `<name>` at every accepted point, one frame each: how the transition state moves with the parameters | at every accepted point |
| `mopt.log`, the screen | a line per accepted point and per failed evaluation | at once |
| `evaluations/eval_NNNN/<name>/` | the optimization behind every evaluation (its own log and trajectory) | as it runs |

The result is `biasopt_parameters.csv`, `biasopt_quantities.csv` (the quantities at the
result with their gradients), and `optimized_<name>.xyz`. The stage `learn` writes the same
page, trials, and paths for every species into `learn_<species>/`, and the accepted points of
all of them into `learn_history.csv`.

## Parameters of chemical species (`learn`) and what they mean

`training` gives, for every species, reference values of expressions of the quantities:
a barrier and a reaction energy computed with the real ligand, a bond length of its
optimized complex.

```json
"training": {
  "PMe3": {"targets": [{"expression": "(E_ts - E_reactant)/kcalmol", "value": 14.2},
                        {"expression": "r_pd_c", "value": 2.11, "weight": 50}]},
  "PPh3": {"targets": [{"expression": "(E_ts - E_reactant)/kcalmol", "value": 17.9},
                        {"expression": "r_pd_c", "value": 2.16, "weight": 50}],
           "start": {"angle": 140}}
}
```

For each species the parameters that minimize `sum_i w_i (expression_i - value_i)^2` are
found by the same method as above (inside the ranges) and written as one row of
`species_parameters.csv`; from then on they are the fixed parameters of that species.
`species_fit.csv` lists every target with its reference and the value of the model, and
`learn_history.csv` the path of every fit.

A run of `learn` into a directory that already has `species_parameters.csv` (with the same
parameters) continues it: the species that are not in today's `training` keep their rows,
and a species that is fitted again starts from its row. Training data that grows (more
targets, more species) is therefore fitted on from where the last fit ended.

```{important}
The parameters of a species are valid only in the range in which the model with them
reproduces the real species: the actual ligand, which has no such parameters, computed at
the original level of calculation. The sum of squares over the training data is the
measure of that, and it is a guide, not a proof: it says how well these targets are
matched, and nothing about quantities that were not among them, or about structures and
reactions outside those the data came from. A fit is a correlation between a few numbers
of a bias potential and a few results of a real system; it
carries no causal statement about why the species behaves as it does. Read
`species_fit.csv` before using a row of the table, give several targets of different kinds
(energies and geometries) per species, and treat a species whose residuals stay large as
not represented by this model.
```

## The species nearest to a set of parameters (`match`)

```json
"match": {"table": "species_parameters.csv", "point": {"well": 2.3, "angle": 131},
          "distance": "euclidean", "scaling": "range"}
```

| Key | Meaning |
|---|---|
| `table` | the CSV table of the species (`species,<parameter>,...`), or `builtin:phosphines`, the 24 phosphines built into mopt-rs ([model_ligands.md](model_ligands.md)); by default that of `learn` in the output directory, then that of `optimizer.domain` |
| `point` | the parameters by name; or `point_file`, a `biasopt_parameters.csv`; by default that of `optimize` |
| `distance` | `euclidean` `sqrt(sum_k w_k (d_k/s_k)^2)`, `manhattan` `sum_k w_k abs(d_k/s_k)`, or `frobenius` |
| `by` | `distance` (default), or `objective`: the model is evaluated with the parameters of every species, and the species are listed by the `objective` they give (a column of the table that is no parameter of the settings is not used; the other keys below are not used) |
| `left_out` | for `objective`: a table like `table` with several rows per species, its parameters from the data without one point each; by default `species_parameters_left_out.csv` beside `table`, which `model_ligand` writes. It gives `spread`, the standard error of the objective (to first order in the parameters) |
| `expected_error` | for `objective`: an expression of `spread` and the columns of the table for the error to be expected, in the unit of the objective; by default `spread` |
| `max_error`, `drop_uncertain` | for `objective`: a species whose expected error is larger is marked in the ranking; with `drop_uncertain` `true` it gets no rank |
| `scaling` | the scale `s_k` of every parameter: `range` (its range over the species; default), `std`, or `none` |
| `weights` | `w_k` by parameter name (1 by default; 0 leaves a parameter out) |
| `rows`, `permute_rows` | for `frobenius`: the parameters as a matrix of `rows` rows (one row per site of the species, the columns the kinds of constants), with the norm of every row reported; with `permute_rows` the smallest distance over the orders of the rows (equivalent sites) |

Columns of the table that are no parameters of the settings are left out, and the log names them;
with a `point` every column needs its value. Parameters of different units (a
well depth and an angle) need a scale to be compared, hence `range` by default. As a matrix
with the rows in the given order, `frobenius` equals `euclidean` on the same numbers; it
differs with `permute_rows` and by the row norms it reports. `species_ranking.csv` lists the
species from the nearest on, with the scaled differences in every parameter.

**The recommendation on the page.** Whenever the parameters of species are known, from a table of
the user, a built-in one, or the stage `learn`, their ranking is a section of
`biasopt_report.html`: a figure of the species in their order (with the expected error as a bar
where there is one), and a table with their parameters and the reason for every species that was left
out. This holds for any kind of species and parameters. A run of `optimize` whose `optimizer.domain`
names a table lists the species nearest to its result without being asked; `match` adds its section
to the page of an `optimize` run in the same directory, or writes a page of its own.

The ranking is as meaningful as the table: see the note above.

## From Python

```python
from mopt_rs import bias_opt

run = bias_opt.run("settings.json", stage="optimize", output_dir="result")
run.parameters          # {"well": 2.31, "angle": 128.4, ...}
run.quantities          # {"E_ts": ..., "E_reactant": ..., ...}
run.gradients["E_ts"]   # {"well": dE_ts/dwell, ...}: the exact derivatives
bias_opt.species("result/species_parameters.csv")   # {"PMe3": {...}, ...}
bias_opt.ranking("result")                           # [("PPh3", 0.12), ...]
```

## Derivations

Notation: `x` the Cartesian coordinates, `p` the parameters, `E(x, p) = E0(x) + E_b(x, p)`
the surface with the bias (`E0` the calculator, `E_b` the bias potentials), `g = dE/dx`,
`H = d^2 E / dx dx`, `T = d^3 E / dx dx dx`. A partial derivative in `p` is at a fixed
structure; only `E_b` has one. `x*(p)` is a stationary point, `E*(p) = E(x*(p), p)`.

**1. The response of a stationary point.** `g(x*(p), p) = 0` for every `p`. Its derivative
in `p` is `H dx*/dp + dg/dp = 0`, so

`dx*/dp = -H^+ dg/dp`, `dg/dp = d^2 E_b / dx dp`.

`H^+` is the inverse on the space without the rigid motions (where the surface does not
depend on them) and the directions of constraints. The formula holds for a minimum and for a
transition state alike; it needs `H` to have no zero eigenvalue on that space (a stationary
point that is about to vanish has one, and the response grows without bound).

**2. The energy with the bias: gradient.**
`dE*/dp = dE/dp + g . dx*/dp = dE_b/dp`, since `g = 0` at `x*`: the structure does not have
to be differentiated at all.

**3. The energy with the bias: Hessian, without third derivatives.** Differentiating
`dE*/dp = (dE_b/dp)(x*(p'), p)` once more,

`d^2 E* / dp dp' = d^2 E_b / dp dp' + (d^2 E_b / dp dx) . dx*/dp' = d^2 E_b / dp dp' - (dg/dp)^T H^+ (dg/dp')`.

Only mixed second derivatives of the bias and the Hessian appear. `T` would enter the third
derivative of `E*`, not the second: this is the same cancellation that makes the first
derivative free of the response (the 2n+1 rule). So the Hessian of an objective made of
energies with the bias is exact, and the optimization takes Newton steps.

**4. The energy without the bias.** `E0*(p) = E0(x*(p))` has
`dE0*/dp = g0 . dx*/dp` with `g0 = dE0/dx = -dE_b/dx` at `x*` (not zero: the bias holds the
structure away from a stationary point of `E0`). Its second derivative is
`dx*/dp^T H0 dx*/dp' + g0 . d^2 x* / dp dp'`, and the second response, from the derivative of
`H dx*/dp = -dg/dp`, is

`d^2 x* / dp dp' = -H^+ [ d^2 g / dp dp' + (dH/dp) dx*/dp' + (dH/dp') dx*/dp + T(dx*/dp, dx*/dp') ]`.

Here the third derivatives `T` of the whole surface do appear, contracted with two
responses. They are not computed for this, so an objective with `E0_` has an exact gradient
and a Hessian built from gradients.

**5. The free energy: why its first derivative needs third derivatives.**
`G*(p) = E*(p) + G_trans + G_rot(x*) + G_vib(H*, x*)` with `H*(p) = H(x*(p), p)`. The
vibrational part is a function of the curvatures, and a curvature changes when the
structure moves: that change is a third derivative of the energy. So `T` enters already in
the gradient,

`dH*/dp = dH_b/dp + T(dx*/dp)`, `[T(u)]_ij = sum_k T_ijk u_k`.

With the mass-weighted Hessian `M^-1/2 H M^-1/2`, its eigenvalues `lambda_k` and
eigenvectors `v_k`, and the Cartesian displacements `d_k = M^-1/2 v_k`, first-order
perturbation theory gives `d lambda_k / dp = d_k . (dH*/dp) d_k` (for a degenerate set the
sum over the set, which is all a symmetric function of the eigenvalues needs). A wavenumber
is `w_k = c sqrt(lambda_k)`, so `dw_k / d lambda_k = w_k / (2 lambda_k)`, and

`dG_vib/dp = sum_k g'(w_k) w_k / (2 lambda_k) [ d_k . (dH_b/dp) d_k + T(d_k, d_k, dx*/dp) ]`.

`g(w)` is the free energy of one vibration: for the harmonic oscillator
`g = h c w / 2 + k T ln(1 - e^-x)` with `x = h c w / (k T)`, and
`g' = h c [1/2 + 1/(e^x - 1)]`; with the quasi-harmonic treatments of `-freq_corr` (Grimme's
interpolation to a free rotor, Truhlar's raised wavenumbers, the Head-Gordon thermal energy)
`g` is the function of the thermochemistry itself, written once more over dual numbers so
that `g'` is its exact derivative (`vib::mode_gibbs`; a test holds the two equal). The
vibrations are those the thermochemistry counts (above `-freq_lowest`).

The rotational part is `G_rot = -k T ln q_rot + const` with `q_rot` proportional to
`sqrt(I_a I_b I_c)` (to `I` for a linear molecule), so with the moments `I_i` and axes `u_i`
of the inertia tensor `I = sum_a m_a (r_a^2 1 - r_a r_a^T)` about the centre of mass,

`dG_rot/dp = -(k T / 2) sum_i u_i . dI u_i / I_i`, `dI = sum_a m_a (2 r_a . dr_a 1 - r_a dr_a^T - dr_a r_a^T)`,

`dr_a` the response of atom `a` less that of the centre of mass. The translational and the
electronic part do not depend on `p` (nor does the symmetry number, as long as the point
group stays). With `-freq_bav molecule` the bound `B` of the free rotor in Grimme's entropy
is the mean moment of inertia of the `n` axes that have one, so the vibrational part also
moves with the structure through it:
`dG_vib/dp += (sum_k dg_k/dB) (1/n) sum_i u_i . dI u_i`, with `dg_k/dB` from a dual number
in the bound (zero with the global bound, the default). Together:

`dG*/dp = dE_b/dp + dG_vib/dp + dG_rot/dp`.

What is computed: `dE_b/dp`, `dH_b/dp = d^3 E_b / dx dx dp` (automatic differentiation of
the bias), and `dx*/dp` are always there, so the first bracket term, the rotation, and the
term of the bound are exact. The term `T(d_k, d_k, dx*/dp)`, one contraction of the third
derivatives of the whole surface per vibration and parameter, needs a calculator (and bias
options) with analytic third derivatives. Without it `dG*/dp` is the derivative at a frozen
shape of the surface around the stationary point: right where the bias changes the
curvatures directly, incomplete where it changes them by moving the structure through an
anharmonic region.

`"free_energy_third_derivatives"` in the settings decides:

| Value | The term |
|---|---|
| `"auto"` (the default) | taken in where the calculator and every bias option answer with analytic third derivatives (the table below); else left out, and the log and `bias_free_energy.csv` of that optimization say so and why |
| `true` | always; a calculator or an option without them is refused with the reason |
| `false` | never (faster, the derivative at a frozen shape) |

The calculator is asked at the first evaluation; it answers with the numbers or says that it
has none. The term is asked for in the form it has in the formula, as contractions with
displacement patterns (the vibrations `d_k` and the responses `dx*/dp`), `m * q` numbers for
`m` vibrations and `q` parameters in one request, never as the full tensor of `(3N)^3`
numbers:

| Part of the surface | Where its third derivatives come from |
|---|---|
| the bias options | automatic differentiation of their energy (a hyper-dual number along two patterns inside a dual number along the third); all options with exact constant derivatives, and AFIR |
| `-os gxtb_rs` (the wheel `gxtb-rs-python`) | its analytic directional cubic force constants (`get_analytic_cubic_force_constants_along`, a 2n+1 assembly on the coupled-perturbed response of the Hessian; no differences) |
| `-os lj` | exact, pair by pair (the check of the whole path: with it `dG*/dp` agrees with differences of whole optimizations) |
| any other ASE calculator with a method `get_analytic_cubic_force_constants_along(patterns, triples, atoms=...)` | that method |
| the built-in g-xTB (`-os gxtb`, all four references and charge models) | its analytic third derivatives along patterns (the 2n+1 rule on the first-order response of every pattern, `pes::native::gxtb::cubic`) |

Measured (the derivative against central differences of whole optimizations with the
parameter moved up and down; the tests `cli_bias_derivatives` for `lj` hold this, the g-xTB
numbers are from a run of this release):

| System | `dG*/dp` | with the term | without | by differences |
|---|---|---|---|---|
| water, g-xTB (`gxtb_rs`), `-kp {k} {r0} 1,2` at `k = 0.3`, `r0 = 1.05` | in `r0` (Hartree/Angstrom) | 0.0467133 | 0.0521846 | 0.0467124 |
| | in `k` | 0.0105537 | 0.0115044 | 0.0105536 |

For water the evaluation took 1.2 s with the term and 0.8 s without; the cost grows with the
number of vibrations times the number of parameters.

Differences of whole optimizations are a reference only as far as the optimizations
converge: with `-tcc` an optimization stops once its next step is below 6e-5 Bohr, and what is
left of that step depends on the parameter. On the soft argon cluster of the quick start
(`biasopt_lj7`, at `e13 = e25 = 0.2`) that puts them up to 0.3 % away from `dG*/dp` (`eq0`,
`eq1`, `ts13`). Taken on by Newton steps with the exact Hessian to a gradient below 1e-13
Hartree/Bohr, the same stationary points give differences of `G` that agree with `dG*/dp`
with the term to 3e-5 or better at all six points, with `-freq_corr none` and with Grimme's
treatment alike.

Nothing is replaced by differences: a calculator without third derivatives gives the
derivative at a frozen shape (`"auto"`, with the note) or is refused (`true`). The second
derivatives of a free energy in the parameters would need fourth derivatives of the surface;
an objective with `G_` has an exact gradient (with the term) and a Hessian built from
gradients.

**The discrete choices of the thermochemistry are kept.** Three things in `G` are counts,
not functions of the structure: the symmetry number (from the point group, found within
`-symm_tol`), the kind of rotor (linear or not), and the vibrations that enter (those above
`-freq_lowest`). Taken anew at every evaluation, each would make `G` jump where it changes
(`k T ln(sigma_1/sigma_2)` for the point group, the free energy of a whole vibration for one
that crosses `-freq_lowest`). So every stationary point keeps those of its first evaluation:
the same symmetry number and rotor, and the same number of vibrations, the largest ones,
counted further when one of them falls below `-freq_lowest`. Where an evaluation finds
others (a bias that lowers the symmetry on purpose, a soft vibration that moves), the run
goes on with those of the start and says so once per stationary point, in the log and in
`biasopt_trials.csv`; `bias_free_energy.csv` of the optimization has both. `G` is then
continuous, and its derivative is that of the kept choices. With `-nosymm` in `optmain`
every structure is C1 (symmetry number 1) throughout. One change cannot be kept this way: a
linear stationary point that bends gains a rotation and loses a vibration, so its `G` jumps;
the run says so and goes on.

For an optimization the treatment of low vibrations matters too: Grimme's (`-freq_corr
grimme`, the default) moves the entropy of a vibration smoothly towards that of a free
rotor, so `G` is smooth in the wavenumbers; Truhlar's raises a wavenumber below the cutoff
to the cutoff, which leaves `G` continuous with a kink where a vibration crosses it.

**6. From quantities to the objective.** For `f(Q_1, ..., Q_m)` with `Q_a(p)`:
`df/dp = sum_a (df/dQ_a) dQ_a/dp` and
`d^2 f / dp dp' = sum_ab (d^2 f / dQ_a dQ_b) (dQ_a/dp) (dQ_b/dp') + sum_a (df/dQ_a) d^2 Q_a / dp dp'`,
the derivatives of `f` in the quantities from hyper-dual numbers through the expression. A
population of the kinetic network is `pop_i(E_1, ..., E_n; t)` of the energies (or free
energies) of the minima and transition states, with `d pop_i / dE_j` from forward mode
through the solver, so `d pop_i / dp = sum_j (d pop_i / dE_j) dE_j*/dp`. A geometric measure
`m(x*)` has `dm/dp = grad m . dx*/dp`.

**7. From a parameter to the constants of the energy.** A parameter `p` enters the bias
options as written constants `t = factor * p` (one place, or several for a group), and a
written constant reaches the constants `c` of the energy by a linear map (a unit, the ends
of a ramp): `dE/dp = sum factor * (dc/dt) * dE/dc`, and the second derivatives likewise with
two such factors, without a curvature term because the maps are linear.

## Sources

The idea that this command serves, a ligand represented by a few constants of a model
potential that are optimized for a reaction and then matched to real ligands, is the
virtual-ligand strategy:

- W. Matsuoka, Y. Harabuchi, S. Maeda, "Virtual Ligand-Assisted Screening Strategy to
  Discover Enabling Ligands for Transition Metal Catalysis", ACS Catal. 2022, 12, 3752
  (doi:10.1021/acscatal.2c00267): a virtual ligand described by two metrics, an electronic
  and a steric one, and the map of a reaction over them. The cone potential `-cp` of mopt-rs
  and MultiOptPy is the steric potential of that paper.
- W. Matsuoka, Y. Harabuchi, Y. Nagata, S. Maeda, Org. Biomol. Chem. 2023, 21, 3132
  (doi:10.1039/D3OB00398A): virtual-ligand-assisted
  screening of phosphine ligands for a chemoselective Suzuki-Miyaura coupling, with a
  virtual ligand whose steric effect is a 12-6 Lennard-Jones potential from its Cl atoms
  instead of the cone potential (the form of `-rp` in the example with palladium below).
- W. Matsuoka, T. Oki, R. Yamada et al., "Virtual Ligand-Assisted Optimization: A Rational Strategy for Ligand
  Engineering", ACS Catal. 2024, 14, 16297 (doi:10.1021/acscatal.4c06003): the parameters of the
  virtual ligand optimized for an objective, the counterpart of the stage `optimize`.
- W. Matsuoka, K. Hirose, R. Yamada, T. Oki, S. Iwata, S. Maeda, J. Chem. Inf. Model. 2025,
  65, 6913 (doi:10.1021/acs.jcim.5c00815; preprint doi:10.26434/chemrxiv-2025-0snj5): from
  optimized parameters to real molecules, the question of the stages `learn` and `match`.

These papers are the source of the idea. The implementation here was written for mopt-rs
and is not taken from them: the derivatives of the stationary points in the constants by
automatic differentiation, the objectives as expressions, the ranges by barrier functions
(Fiacco and McCormick, cited above), the populations and their derivatives
([kinetics.md](kinetics.md)), and the three stages as separate runs. How its results compare
with those of the papers' own programs has not been examined.

In the palladium example of the [quick start](quickstart.md) the virtual ligand is BiCl3 on
the metal: the Bi-Cl equilibrium length of a harmonic restraint is the electronic metric (a
longer Bi-Cl bond lowers its antibonding orbital and takes charge from Bi, so the ligand
accepts more and donates less: more electron-withdrawing), and the scale of a Lennard-Jones
potential between the Cl atoms and the substrate is the steric one.

## What is not there

- An objective given as a Python function (the expressions cover ratios, logarithms, and
  weighted sums; a callable is not passed through).
- The Hessian of objectives of `E0_`, measures, and populations (third derivatives of the
  surface would be needed); their optimization uses the gradients.
- The third derivatives of the surface in the derivative of a free energy (derivation 5) for
  calculators other than those of the table there: by default the term is left out for them
  (with a note), and `true` refuses them.
- A free energy without a step where a linear stationary point bends (derivation 5).
- The free energy with constraints or in a periodic cell.
- A cell that varies (`-vc`) and ONIOM microiterations (as for `-bias_derivatives`).
