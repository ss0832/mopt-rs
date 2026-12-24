# Bias potentials

Bias potentials are added to the surface being optimized (or to one state of a combined
surface). All built-in ones have exact gradients and Hessians (automatic differentiation, the
hand-written derivatives of AFIR, the Schur complement of the microiterated ones, and the
exact Hessian of the RMSD metadynamics of `confsearch` through Horn's quaternion matrix, the
analytic pair functions of `-af`) and
work in isolated systems and in 1D, 2D, and 3D periodic cells: distances, angles, and fragment
centroids use minimum images along the periodic axes; absolute positions are taken from the
image nearest to the reference point. Each built-in potential is checked with
`pes::term_check` (finite differences, lattice translations of single atoms, no wrapping along
non-periodic axes) in skewed cells. Only user callbacks without a Hessian get one from
differences of their gradient (below).

Angles (`-ka` excepted, which follows MultiOptPy's series near 0 and 180 degrees, the angle
of `-ubias`, the angle variable of `-metad`, the cone of `-cp`, and angle constraints) are
computed as `atan2(|a x b|, a . b)`, which keeps the value and its derivatives accurate up to
the linear geometry; the arc cosine of the normalized dot product loses all digits there.

## Stress

In a periodic cell every bias built on `GeometricBias` (all options except `-ma`, `-smp`,
`-aerp`, `-aerpv2`) returns its stress analytically: under the homogeneous strain
`r -> (1 + e) r` every position and every minimum-image lattice shift scales, so the nine
strain components are differentiated by forward-mode automatic differentiation, symmetrized
and divided by the volume as in `pes::stress`. Fixed points of a bias (`-vpp`, `-fp`, `-vpwp`,
`-nrp`) stay where they are. AFIR has its own analytic stress and strain Hessian, and so
have the coordinates of `-af` that are made of atom pairs (`wmean`, `cn`, `pairs`). The
microiterated biases have none; variable-cell runs difference their energy along the strain.
`tests/term_contracts.rs` compares the stress of every geometric option with central
differences of its energy in a triclinic cell and in a slab.

## What a term declares

Every in-process term (`pes::PesTerm`) says whether its value depends on where the structure
is in space (`frame`) and on more than the structure (`history`), and can be copied with its
own state (`fork`, `pes::term::fork_term`). `pes::term::frame_invariant` is the one place that
decides whether a surface may have its rigid-body motions removed; terms that do not say are
`Absolute` and `Stateful`.

| Options | Frame | History |
|---|---|---|
| `-ma`, `-rp`, `-rpv2`, `-rpg`, `-cp`, `-kp`, `-kpv2`, `-akp`, `-ka`, `-kav2`, `-up`, `-kda`, `-kdav2`, `-kdac`, `-kopa`, `-kopav2`, `-brp`, `-wp`, `-awp`, `-lmefp`, `-lmefpv2` | invariant | static; iteration ramp where a constant is given as `start,end` |
| `-af`, `-pull` | invariant | static; iteration ramp with `sched=` over the iterations or a `target=` that moves |
| `-orient`, `-softbody` | invariant | static |
| `-vpp`, `-fp`, `-wwp`, `-vpwp` | absolute (a fixed point or a Cartesian axis) | static |
| `-nrp` | absolute (the origin, see below) | time-dependent |
| `-metad` | invariant | stateful (deposited Gaussians) |
| `-smp`, `-aerp`, `-aerpv2` | invariant | stateful (the inner minimization starts from the previous solution, which can decide the minimum where there are several) |
| `-ubias` | absolute with `x`, `y`, `z`, invariant otherwise | time-dependent with `t`, iteration ramp with `it`, static otherwise |

## A calculator with static biases

`pes::biased::BiasedCalculator` wraps a calculator and static terms into one `Calculator`
(energy, gradient, Hessian, and stress with the terms; `evaluate_parts` also reports the bare
energy, like `energy` and `biased_energy` of a job). It refuses any term whose history is not
static, naming it: a calculator is called without the iteration, the time, or the order of the
evaluations.

## Hessians of the terms on request

`PesExpr::evaluate` evaluates its terms with Hessians even for a gradient-only request, since
the optimizer adds the exact Hessian of its biases to its quasi-Newton Hessian at every
iteration. `PesExpr::evaluate_as_requested` evaluates them with Hessians only when the request
asks for one. Measured with `tests/term_contracts.rs`
(`bias_hessians_follow_the_request`, 18 argon atoms with seven bias terms, 20 repetitions of a
gradient-only evaluation of the surface from given calculator results, unoptimized test
build): 157 ms per evaluation with the Hessians of the terms, 11 ms as requested. The energies
and gradients agree to rounding (dual instead of hyper-dual numbers).

## Built-in options

The options, argument groups, and units are those of MultiOptPy (`optmain`, and later
`nebmain` and `ieipmain`). Several groups can follow one option; groups whose constant is zero
are skipped. Spring constants marked *ramp* accept `start,end`, changed linearly over 300
iterations as in MultiOptPy.

| Option | Arguments per group | Energy |
|---|---|---|
| `-ma` | gamma[,end] (kJ/mol), fragment 1, fragment 2 | AFIR |
| `-kp` | k (a.u., ramp), r0 (A, ramp), atom pair | `k/2 (r - r0)^2` |
| `-kpv2` | k, r0, fragment 1, fragment 2 | same, between centroids |
| `-akp` | De, k (a.u.), r0 (A), atom pair | Morse well |
| `-ka` / `-kav2` | k, theta0 (deg), 3 atoms / 3 fragments | `k/2 (theta - theta0)^2` |
| `-kda` / `-kdav2` | k, phi0 (deg), 4 atoms / 4 fragments | `k/2 (phi - phi0)^2` (wrapped) |
| `-kdac` | k, n, phi0 (deg), 4 fragments | `k/2 (1 - cos(n phi - phi0))` |
| `-kopa` / `-kopav2` | k, chi0 (deg), 4 atoms / fragments (center first) | out-of-plane angle |
| `-vpp` | k, r0 (A), point x,y,z (A), atoms, order p | `k/p (|r - P| - r0)^p` per atom |
| `-up` | c (kJ/mol), atoms | pulls atoms toward their centroid |
| `-fp` | k x,y,z, order x,y,z, point x,y,z (A), atoms | `sum k_c (x_c - x0_c)^p_c` |
| `-brp` | upper k, lower k (1/Bohr), upper, lower (A), fragments | soft distance range |
| `-lmefp` / `-lmefpv2` | F (pN), two pairs / one pair | constant pulling force |
| `-rp` | well scale, distance scale, fragment 1, fragment 2, `scale` or `value` | UFF LJ |
| `-rpv2` | well, distance, length (A), A, B, n, m, center pair, targets, `scale`/`value` | LJ around a point on a bond |
| `-rpg` | LJ well (kJ/mol), LJ distance (A), Gaussian well, center, range, fragments | LJ minus Gaussian |
| `-cp` | well (kJ/mol), distance (A), cone angle (deg), center, 3 atoms, targets | cone repulsion |
| `-wp` / `-wwp` / `-vpwp` / `-awp` | wall (kJ/mol), geometry, a,b,c,d (A), targets | flat-bottomed wells |
| `-smp` | well (kJ/mol), distance (A), cavity scale, particles, targets | spacer-model solvent (microiterations) |
| `-metad` | `bond`/`angle`/`dihedral`/`outofplain`, height (kJ/mol), width (A or deg), atoms | metadynamics (Laio, Parrinello, Proc. Natl. Acad. Sci. U.S.A. 2002, 99, 12562) |
| `-aerp` / `-aerpv2` | eps (kJ/mol), six semi-axes (A), distance (A), root,axis atoms, off-targets | asymmetric ellipsoids (microiterations) |
| `-softbody` | attraction (carbon atoms), repulsion, attraction to a vacant site (kJ/mol), crowding ((kJ/mol)^(1/2)), distance (A), ratio of the axes, flatness (1 and 1: a sphere), root,axis atoms, atoms left out, metals | the bulk of a substituent of a model ligand (experimental, see [model_ligands](model_ligands.md)) |
| `-nrp` | inner, outer wall (A), two times (ps), two force constants (kcal/mol/A^2) | nanoreactor (Wang et al. 2014) |
| `-ubias` | expression | user-defined, see below |
| `-af` | kind, groups, `key=value` | artificial forces and walls on coordinates (experimental), see below |
| `-orient` | `cone` K, angle (deg), 4 groups / `axis` K, 4 groups | direction of approach (experimental), see below |
| `-pull` | F (nN), two atoms or groups | constant pulling force between atoms or centroids, see below |

`-smp`, `-aerp`, and `-aerpv2` minimize auxiliary variables (particle positions, ellipsoid
rotations) at every evaluation with the microiteration machinery shared with ONIOM
(`pes::microiter`, with mode kill); the term is the relaxed energy, its gradient the envelope
gradient, and its Hessian the Schur complement over the auxiliary variables. Differences from
MultiOptPy are listed in [migration_surfaces.md](migration_surfaces.md).

Constants for which no energy is real are refused when the option is read, with the option
named: `-akp` needs a positive well depth and a force constant that is not negative
(`sqrt(k / 2 De)`), `-vpp` a nonzero integer order (`(|r - P| - r0)^p` is negative inside the
sphere), and `-fp` integer orders for the components it acts on (`x_c - x0_c` takes both
signs). MultiOptPy evaluates these as NaN.

The centre of the spheres of `-nrp` is the origin in every command: MultiOptPy's
`NanoReactorPotential.calc_energy` measures each atom by the norm of its position
(`torch.linalg.norm(geom_num_list, dim=1)`). The term is therefore fixed in space (absolute
frame), and optimizers neither recentre nor rotate a structure held by it. The nanoreactor
runs of `mapper` place the centre once at the centroid of their starting structure, also a
fixed point.

## Artificial forces on a coordinate (`-af`), orientation terms (`-orient`), pulling (`-pull`)

```{warning}
`-af` and `-orient` are **experimental**. Apart from `-af wmean` with its defaults, which is
the AFIR function, they are an extension of mopt-rs by its author and not a published
method. Their derivatives are tested against finite differences, and their behaviour on
model barriers and on small molecules (below); they are not validated on reactions. A run
that uses them says so once in its log. Check the paths they give.
```

AFIR (`-ma`) is one member of a family: a smooth coordinate `s(x)` of the structure, pushed
with a constant generalized force `alpha`,

```
E(x) = alpha s(x)
```

In AFIR `s` is the weighted mean distance of two fragments and `alpha` comes from a collision
energy `gamma`. `-af` lets the coordinate, its weights, and the way the strength is given be
chosen one by one, and it takes angles, dihedral angles, and out-of-plane coordinates as well
as distances. **With `alpha > 0` (a positive `gamma`) the term lowers `s`; with a negative one
it raises `s`.** This one sign rule holds for every coordinate: a positive strength pushes two
fragments together, closes an angle, turns a dihedral in the negative sense, lowers a centre
towards and through the plane of its neighbours, and lowers a coordination number.

```
optmain x.xyz -ma 100 1-3 4,5                              # AFIR as before
optmain x.xyz -af wmean 1-3 4,5 gamma=100                  # the same function through -af
optmain x.xyz -af wmean 1-3 4,5 gamma=100 p=8 cut=4.0,6.0  # other exponent, far pairs cut
optmain x.xyz -af centroid 1-3 4,5 alpha=0.01              # centroid distance, alpha given
optmain x.xyz -af wmean 1-3 4,5 6-9 gamma=100 norm=fragments   # three fragments
optmain ethane.xyz -af dihedral 3 1 2 6 gamma=15           # a threefold torsion
optmain nh3.xyz -af oop 1 2,3,4 gamma=30                   # umbrella inversion
optmain x.xyz -af angle 2 1 3 gamma=-120                   # open an angle (negative gamma)
optmain x.xyz -pull 2.0 1 12                               # 2 nN between atoms 1 and 12
```

`-ma` itself is unchanged: it runs its own code, and its numbers are the same in every bit
(`tests/afir_reference.rs` holds them as they were in 2.3.0).

### Syntax

```
-af KIND GROUP GROUP [GROUP ...] [key=value ...]  [+ KIND GROUP ... [key=value ...]] ...
```

A bias starts at a `KIND` word. `GROUP`s are atom lists as in the other options (`1-3,7`,
counted from 1); a group stands for its centroid where the coordinate is made of points.
`key=value` arguments belong to the component before them. `+` adds another component to the
same bias (one term, one label, one normalization, one schedule); a `KIND` word without `+`
before it starts the next bias. In a settings file the key is `artificial_force` with the
same words as a list of strings:
`"artificial_force": ["wmean", "1-3", "4,5", "gamma=100", "p=8"]`.

A component of two fragments with more than two groups stands for all pairs of them, in the
order (1,2), (1,3), ..., (2,3), ..., each with the same keys.

Written lengths are Angstrom and written angles degrees (`span`, `target`, `width`, `min`,
`max`, `soft`, `cut`, `r0`, `ref`, `edge`); `gamma` is kJ/mol; `alpha` and `k` are atomic
units of the coordinate (Hartree/Bohr and Hartree/Bohr^2 for a length, Hartree/rad and
Hartree/rad^2 for an angle, Hartree for a coordination number).

### Coordinates (`KIND`)

| KIND | groups | coordinate `s` |
|---|---|---|
| `wmean` | 2 or more fragments | `sum_ij w_ij r_ij / sum_ij w_ij` over `i` in A, `j` in B, `w_ij = S(r_ij) ((R_i + R_j) / r_ij)^p` (covalent radii `R`; the AFIR function) |
| `centroid` | 2 or more fragments | `\|c_A - c_B\|`, `c` the centroid (mean position) of a fragment |
| `pair` | 2 atoms | `r_ij` |
| `cn` | 2 or more fragments | coordination number `sum_ij S(r_ij) / (1 + exp(beta (r_ij - r0_ij)))` |
| `angle` | 3 groups, the vertex second | the angle, rounded at 0 and 180 degrees (below) |
| `dihedral` | 4 groups | the turn of the dihedral angle from a reference (below) |
| `oop_angle` | centre, 3 neighbours (`1 2,3,4` or four groups) | the mean angle of the three bonds of the centre to the plane of the neighbours |
| `oop` | centre, 3 neighbours | the signed height `h` of the centre over that plane (a length) |
| `pairs` | 2 or more fragments | every `r_ij` on its own; only for walls (below) |

**Exponent `p` (`p=`, default 6).** Any positive number. A small `p` weights all pairs alike
(towards the mean distance), a large `p` leaves the nearest pairs. The derivative of the
weighted mean in one pair distance is `w_k ((1 - p) + p s / r_k) / sum w`: pairs farther than
`p s / (p - 1)` are pushed apart weakly. This is a property of the function at every `p`
(also of `-ma`), not of the implementation.

**Smooth cutoff (`cut=r_on,r_off`; default none).** `S(r) = 1` up to `r_on`,
`S = 1 - 10 t^3 + 15 t^4 - 6 t^5` with `t = (r - r_on) / (r_off - r_on)` between, `0` from
`r_off` on; value, first, and second derivative are continuous at both ends. It applies to
`wmean`, `cn`, and `pairs`. Where every pair of a `wmean` is beyond `r_off` the weights sum to
zero; there `s` is the distance of the nearest pair. That continuation is continuous (when
the last pair leaves the cutoff, the weighted mean is exactly that distance), but its gradient
has a kink where the nearest pair changes; the first time it is used in a run a warning is
written to the log. Choose `r_on` well beyond the contact distances of the atoms that should
carry the force: the cutoff is there to drop far pairs and to make sums over periodic images
finite, and inside the switching zone a pair above the mean is pushed outwards (it lowers the
mean by leaving it).

**Coordination number.** `r0_ij = r0scale (R_i + R_j)` with `r0scale=4/3` by default (the
midpoint of the counting function of D3, Grimme et al., J. Chem. Phys. 2010, 132, 154104), or
one `r0=` for all pairs; `beta=8` per Angstrom by default. This is not the coordination
number of `mdmain -cv coordination:`, which is `sum (1 - q^n) / (1 - q^m)` with `q = r / r0`
and one `r0` (2.0 Angstrom) for every pair: the one here depends on the elements through the
covalent radii and falls off exponentially. `E = alpha s` lowers the coordination number for
`alpha > 0`: bonds between the fragments are formed with a **negative** strength.

**Angle.** With `a = c_I - c_J`, `b = c_K - c_J`:

```
theta_e = atan2( sqrt(|a x b|^2 + e^2 |a|^2 |b|^2), a . b ),   e = 0.02
```

Without `e` this is the angle `atan2(|a x b|, a . b)` of the other terms, whose gradient has
no direction at 0 and 180 degrees (the angle is a cone there) and whose second derivative
grows as `1 / sin(theta)`. With it the coordinate is smooth wherever the three points are
apart: in the true angle it is `atan2(sqrt(sin^2 theta + e^2), cos theta)`, with the slope
`sin(theta) / sqrt(sin^2(theta) + e^2)`. Between 8 and 172 degrees it is the angle to 0.1
degrees (to 0.02 between 30 and 150) and the force is within 1 % of `alpha`; the force is
half there 0.7 degrees from the line and zero on it, where the coordinate has its largest
value, 178.85 degrees. A force that opens an angle therefore brings the three atoms to the
line and holds them there, with a finite curvature. It does not go "through" 180 degrees:
the angle of three points does not tell the two sides apart (at a pyramidal centre `oop`
does).

**Dihedral (`ref=`, `edge=`).** `alpha phi` is not a function on the circle (a full turn
would change it by `2 pi alpha`), so the coordinate is the turn from a reference, bent back
smoothly before the point opposite the reference:

```
x = phi - phi_ref wrapped into (-pi, pi]          (phi: IUPAC sign, as -kda)
s = x                                              for |x| <= pi - w
s = sign(x) ( (pi - w) + w u - 2 pi u^3 + pi u^4 ),  u = (|x| - (pi - w)) / w,   beyond
```

`phi_ref` is the dihedral of the structure the bias is built for (`ref=` sets it; with
`ref=0` the coordinate is the dihedral itself), `w` is `edge` (15 degrees). `s` is odd,
periodic, and twice continuously differentiable everywhere, also across the point opposite
the reference, so there is no branch cut: the wrap of `phi` and the `+-180` line of the
arc tangent are inside the function. Within `180 - edge` degrees of the reference the force
is exactly `alpha`. In the last `edge` degrees the function turns back: its extremum
(166.2 degrees) is 0.88 `edge` before the opposite point, 166.8 degrees from the reference,
and beyond it the bias pushes back. **A full turn is not possible**: the bias turns the
dihedral by at most 167 degrees and holds it there. That is enough to cross one torsional
barrier of any multiplicity (the next well of an n-fold torsion is `360 / n` degrees away);
a further turn is a new run from the new structure. In exchange the term is a function of
the structure alone (static, usable in every command). Where three consecutive groups are
collinear the dihedral does not exist; the switch of `-kda` turns the term off there, and on
the way there the force on the end atoms grows as `1 / sin` of the bond angle, as for every
dihedral term.

**Out-of-plane height and angle.** For a centre `i` and three neighbours `j1, j2, j3` in the
order given,

```
u = (r_j2 - r_j1) x (r_j3 - r_j1),   n = u / |u|,   h = n . (r_i - r_j1)
omega = (1/3) sum_j atan2(h, sqrt(d_j^2 - h^2)),   d_j = |r_j - r_i|
```

`h` (`oop`) is the height of the centre above the plane of the neighbours, a length;
`omega` (`oop_angle`) is the mean angle of the three bonds to that plane
(`sin omega_j = h / d_j`). Both are positive on one side and negative on the other, zero at
the planar structure, and smooth there (`dh/dr_i = n`); the angle of `-kopa` (a bond above
the plane of the two other bonds) and an improper dihedral are singular where two bonds
become collinear. Swapping two neighbours changes the sign. Where the three neighbours are
collinear there is no plane and the run stops with an error that names them. For ammonia
(N-H 1.012 Angstrom, H-N-H 107.8 degrees) `h = 0.364` Angstrom and `omega = 21.1` degrees.

### Strength, and what `gamma` means

| keys | `alpha` |
|---|---|
| `gamma=G`, the distances `wmean`, `centroid`, `pair` | `G / ((2^(-1/6) - (1 + sqrt(1 + \|G\| / eps))^(-1/6)) R0)`, `R0 = 3.8164` Angstrom, `eps = 1.0061` kJ/mol (two argon atoms; as `-ma`) |
| `gamma=G calib=uff`, `wmean` and `pair` | per atom pair, inside the weighted mean: `E = sum w_ij alpha_ij r_ij / sum w_ij`, `alpha_ij` from the same formula with `eps_ij`, `R0_ij` of the two elements |
| `gamma=G span=D`, every coordinate | `(pi / 2) G / D` |
| `gamma=G n=N`, `dihedral` | `N G / 2` (`span = 180 / N` degrees) |
| `alpha=A`, every coordinate | `A` |

For the coordinates other than distances, **`gamma` is the height of the barrier that the
force just removes**. `alpha s` tilts the surface along `s`. For a barrier of the height `B`
whose top is the distance `D` (the span) from the minimum, the tilted surface keeps a minimum
on the starting side as long as `|alpha|` is below the largest slope of the barrier; at that
slope the minimum and the top merge. For the cosine
`V = B/2 (1 - cos(pi (s - s_min) / D))` the largest slope is `pi B / (2 D)`, hence
`alpha = (pi / 2) gamma / span`. For a torsion `B/2 (1 - cos n phi)` the span is `pi / n` and
`alpha = n gamma / 2`: for ethane (`n = 3`, 12 kJ/mol) the barrier is gone at `gamma = 12`.
For a symmetric quartic double well `B (s^2 / D^2 - 1)^2` (an inversion) the largest slope is
`8 B / (3 sqrt 3 D)`, 2 % less than the cosine's, so the same rule removes its barrier at
`gamma = 0.98 B`. (The rule `alpha = gamma / span`, the work of the force over the span,
would need `gamma = 1.54 B` for the double well and `1.57 B` for the cosine.)

| KIND | model of the barrier | default span |
|---|---|---|
| `dihedral` | `B/2 (1 - cos n phi)` | `180 / n` degrees, `n=3` |
| `angle` | a double well about the linear arrangement | 180 degrees less the angle in the structure the bias is built for |
| `oop_angle`, `oop` | a double well about the planar arrangement | the angle, the height in that structure |
| `cn` | none: `gamma` needs `span=` | |

The default spans of `angle`, `oop_angle`, and `oop` are read once from the structure the
term is built for (the start of the run) and are constants of the term from then on; nothing
in the run changes them. A structure that is already linear or planar has no default and
needs `span=`.

What happens after the barrier depends on the coordinate. On model surfaces with a barrier
`B` (the tests of `pes::bias::artificial_force`; the structure is relaxed downhill in small
steps, so that no barrier is jumped):

| model | `gamma` | where the structure ends |
|---|---|---|
| torsion `B/2 (1 - cos 3 phi)` | `0.5 B` | turned by 10.0 degrees, in its well |
| | `0.99 B` | in its well (the well ends at 30 degrees) |
| | `1.01 B` | turned by 165.9 degrees: over the barrier and on, to where the coordinate bends back |
| | `1.5 B`, `target=-120` | in the next well, 120 degrees on |
| torsion `B/2 (1 - cos 2 phi)`, `n=2` | `0.99 B`, `1.01 B` | 41.0 degrees (in its well), 166.1 degrees |
| double well in `h` or `omega`, minima at `+-s0` | `0.5 B`, `0.97 B` | `0.88 s0`, `0.63 s0`: on its side |
| | `0.99 B`, `2 B` | `-1.16 s0`, `-1.27 s0`: through the plane, in the other well |
| double well in the angle about the line (minimum 65 degrees from it) | `-0.97 B` | still bent, more than 36 degrees from the line |
| | `-0.99 B`, `-2 B` | 180.000 degrees: on the line |

- **Dihedral.** With `gamma` below the barrier the dihedral turns by `asin(gamma / B) / n`
  and stays in its well. Above it nothing holds it: it turns on over the next wells to where
  the coordinate bends back, about 165 degrees from the start (the log says so when it gets
  there). To end in a chosen well give the turn as a target,
  `-af dihedral 3 1 2 6 gamma=18 target=-120`.
- **Out-of-plane.** Above the barrier the centre goes through the plane and stays in the
  other well, which the tilt has made deeper; the outer wall of the well stops it. A target
  that moves from one well to the other (`target=0:0.36,40:-0.36`) takes the centre along
  when `gamma` is above the barrier and leaves it behind when it is below.
- **Angle.** The force takes the three atoms to the line, the top of the barrier, and holds
  them there. Without the bias the structure then falls to either side.

On a real surface the barrier is not the model's, so `gamma` is a guide there, not a
threshold. With GFN-FF (`tests/artificial_force.rs`; each barrier is measured by the test
itself, as the energy of the structure held at the top less that of the minimum), from the
optimized minimum, `optmain -opt rsirfo_bfgs`:

| molecule, coordinate | barrier `B` (GFN-FF) | `gamma = B / 2` | `gamma = 2 B` |
|---|---|---|---|
| ethane, `dihedral 3 1 2 6` | 11.1 kJ/mol | turned by 10.7 degrees | turned by 166.2 degrees (49 iterations); with `target=-120` it ends in the next minimum, 120.0 degrees on, with the energy of the first (43 iterations) |
| ammonia, `oop 1 2,3,4` (`h0 = 0.361` Angstrom) | 17.8 kJ/mol | `h = 0.88 h0` | `h = -1.29 h0`: inverted (13 iterations); `gamma = -2 B` raises the centre to `1.29 h0` |
| ammonia, `oop_angle 1 2,3,4` | 17.8 kJ/mol | `h = 0.88 h0` | `h = -1.29 h0` (16 iterations) |
| water, `angle 2 1 3` (106.1 degrees), negative `gamma` | 101.5 kJ/mol to the linear structure | opened to 115.8 degrees | on the line (178.9 degrees, the largest value of the coordinate); `gamma = +B / 2` closes the angle to 98.1 degrees |

These are three small molecules with one force field; they show that the terms do what the
models say, not how they behave in a search.

`calib=uff` takes the van der Waals distance `x` and well depth `D` of UFF (Rappe et al., J.
Am. Chem. Soc. 1992, 114, 10024) with the geometric means of the two atoms, scaled so that an
argon pair gives the values above: `R0_ij = R0 sqrt(x_i x_j) / x_Ar`,
`eps_ij = eps sqrt(D_i D_j) / D_Ar`. The shorter distance of a pair of light atoms raises
`alpha` and its shallower well lowers it, so the change is modest: with the UFF table of
mopt-rs, at `gamma = 100` kJ/mol `alpha_ij` is 0.87 times the argon value for H-H and C-C,
0.86 for C-H, 0.88 for C-N, and 0.90 for O-H (0.95, 0.90, 0.92, 0.91, 0.96 at 300 kJ/mol).

`alpha(gamma)` of the argon model does not go to zero with `gamma`: for `gamma -> 0` it tends
to `+-24 * 2^(1/6) eps / R0`, 7.10 kJ/mol/Angstrom (0.118 nN), with the sign of `gamma`, and
it is zero at `gamma = 0`. A force that has to vanish smoothly is given as `alpha=` (or with
`span=`).

### Towards a target value (`target=`)

```
E = alpha (sqrt((s - s0)^2 + delta^2) - delta)
```

with `target=s0` and `width=delta` (default 0.05 Angstrom, 0.05, or 2 degrees): the constant
force `alpha` towards `s0` from both sides, harmonic with `alpha / delta` within `delta` of
it (`|s - s0|` itself has no second derivative at `s0`). The strength must be positive. A
target that moves is written as knots over the iterations, `target=0:0.36,200:-0.36`: linear
between the knots, constant outside. The structure follows the target as long as the barrier
in its way is below `gamma`, and stays behind otherwise. For a dihedral the target is a turn
from the reference.

### Walls (`min=`, `max=`, `k=`)

```
E = k/2 sp(s0 - s)^2   (min=s0: keeps s above s0)
E = k/2 sp(s - s0)^2   (max=s0: keeps s below s0)
sp(x) = soft ln(1 + exp(x / soft))
```

`soft=` is 0.05 Angstrom, 0.05, or 2 degrees by default: `sp(x)` is `x` far outside the wall
and decays as `soft exp(-|x| / soft)` inside, so the wall is `k/2 (s0 - s)^2` outside with
every derivative continuous. A component may have a strength and walls together (the force
stops at the wall; both use the same `s`), or walls alone. With `pairs` the wall acts on
every atom pair of two fragments:

```
-af wmean 1-3 4,5 gamma=150 min=2.2 k=0.05      # push, but not below 2.2 Angstrom
-af pairs 1-3 4,5 min=1.2 k=0.5                 # no two atoms closer than 1.2 Angstrom
```

Walls are not scaled by the normalization or by the schedule of the bias. The flat-bottomed
wells `-wp` and the range `-brp` between centroids stay as they are.

### Several components in one bias (`+`, `norm=`, `weight=`)

For components `c` (the fragment pairs of a component with several groups, or components
joined with `+`):

| `norm=` | energy | meaning |
|---|---|---|
| `none` | `sum_c alpha_c s_c` | the same as separate terms, and as several `-ma` |
| `fragments` | `1 / (N - 1) sum_c alpha_c s_c`, `N` the number of different fragments | each fragment is in `N - 1` pair terms; the factor keeps the total force on a fragment near that of the two-fragment case |
| `weights` | `sum_c lambda_c alpha_c s_c`, `lambda_c = weight_c / sum weight` | the weights `weight=` (positive, default 1) are normalized to `sum lambda = 1` |

With two fragments the three are the same and `norm=` is not needed. From three fragments on
they differ, and the forces with them, so **`norm=` must be given**; the option is refused
without it, with the three words. Each component has its own strength:

```
-af wmean 1-3 4,5 gamma=100 + wmean 4,5 6-9 gamma=60 + centroid 1-3 6-9 alpha=0.002 norm=fragments
```

### Schedules (`sched=`, `over=`)

A schedule is a factor `f` on the strength of every component of the bias, given as knots.
It is fixed by the user before the run; nothing in the run (no gradient, no progress, no
result) changes it.

- **Over the iterations** (`over=it`, the default): `sched=0:0,100:1,200:1,300:0` is a ramp
  up over 100 iterations, a hold, and a ramp down. Linear between the knots, constant before
  the first and after the last. The factor multiplies `gamma` where the strength is a `gamma`
  (so `-ma g1,g2 A B` is `-af wmean A B gamma=g2 sched=0:g1/g2,300:1`), and `alpha`
  otherwise. At the factor 0 the term is exactly zero; just above it a `gamma` of the argon
  model still gives the 7.1 kJ/mol/Angstrom above, so a ramp to zero in `gamma` ends with a
  step. Ramp `alpha=` to end smoothly.
- **Over the coordinate itself** (`over=s`): `sched=2.0:1,3.5:0.2 over=s` has the full force
  below 2.0 Angstrom and a fifth of it above 3.5. The energy is the integral of the scheduled
  force,

  ```
  E(s) = integral_0^s alpha(gamma f(u)) du
  ```

  so that the force at `s` is exactly that of `gamma f(s)`, and the bias is a potential of
  the structure alone (static, with exact derivatives). Between two knots `f` follows
  `10 t^3 - 15 t^4 + 6 t^5` (continuous second derivative). The product
  `alpha(gamma f(s)) s` is not used: its force has the extra part `s d alpha / ds`, which
  inside a ramp is many times the force itself and can point the other way. With `over=s`
  the bias has one component and no `target=`, and a `gamma` of the argon model needs
  factors above zero (give `alpha=` for a force that fades out). The integral is a 16-point
  Gauss-Legendre rule on every piece between knots.

### Periodic systems (`images=`)

`images=min` (default): every pair once, at its minimum image, as `-ma`. The energy is
continuous, and its gradient has a step where the minimum image of a pair changes; with
`cut=` and `r_off` not above the radius of the sphere inscribed in the Wigner-Seitz cell
those pairs have no weight and the step is gone.

`images=all` (`wmean`, `cn`, `pairs`; needs `cut=`): every image of fragment B around every
atom of fragment A within `r_off`,

```
s = sum_ij sum_T w(|d_ij + T|) |d_ij + T| / sum_ij sum_T w(|d_ij + T|)
```

over the lattice translations `T` of the periodic axes. An image enters and leaves with the
weight zero, so the energy, its gradient, and its Hessian are continuous for any cell,
however small or sheared; no pair is counted twice, since only the images of B are taken.
The stress is exact (a strain scales `d_ij + T` as a whole). The other coordinates use
minimum images as the other restraints do.

### Orientation terms (`-orient`)

A distance does not say from where one fragment approaches another.

| form | energy | constants |
|---|---|---|
| `cone K THETA A B P Q` | `Kc/2 sp(cos THETA - cos theta)^2`, `cos theta = u . v / \|v\|`, `v = c_A - c_B`, `u` the unit vector from `c_P` to `c_Q`; `Kc = K / sin^2 THETA` | `K` in Hartree/rad^2 (as `-ka`), `THETA` in degrees (1 to 179) |
| `axis K A B P Q` | `K/2 \|v x u\|^2`: the squared distance of `c_A` from the line through `c_B` along `u` | `K` in Hartree/Bohr^2 (as `-kp`) |

The cone keeps the direction from B to A within `THETA` of the axis from P to Q; near the
edge of the cone it is `K/2 (theta - THETA)^2`, zero inside. It is written in the cosine
because the angle itself has no derivative at `theta = 0`, the middle of the cone, where an
ideal attack starts; `soft=` (degrees, default 2) rounds the edge as for the walls. For a
backside attack of a nucleophile `N` on a carbon `C` with the leaving group `L`:
`-orient cone 0.5 30 N C L C`. The axis is made of atoms, so both terms are invariant under
rigid motions. A dihedral angle is held by `-kda` / `-kdav2` (harmonic) and `-kdac` (cosine);
`-orient` adds nothing there. Settings-file key: `orientation_bias`.

### An explicit pulling force (`-pull`)

```
-pull F A B [sched=... [over=s]] [F A B ...]
```

`E = -F |c_A - c_B|` with `F` in nN: a constant force `F` that pulls the two atoms, or the
centroids of the two groups, apart along the line between them (the external force is
explicitly included, EFEI: Ribas-Arino, Shiga, and Marx, Angew. Chem. Int. Ed. 2009, 48,
4190). A negative `F` presses them together. Several groups of three give several forces.
A force on a centroid is shared equally by the atoms of the group. `sched=` after a group is
the schedule over the iterations or over the distance, as above. It is the `-af` term
`centroid A B alpha=-F` with `F` converted (1 nN = 0.0121378 Hartree/Bohr; 1 Hartree/Bohr =
82.387 nN). Settings-file key: `pulling_force`.

`-lmefp` and `-lmefpv2` stay, with MultiOptPy's arguments and unit:

| | `-lmefpv2 F a,b` | `-lmefp F a1,b1 a2,b2` | `-pull F A B` |
|---|---|---|---|
| unit of `F` | pN | pN | nN (1 nN = 1000 pN) |
| energy | `-F r_ab` | `-(F/2) (r_a1b1 + r_a2b2)` | `-F \|c_A - c_B\|` |
| what is pulled | one atom pair | two atom pairs, each with half the force | two atoms or two centroids |
| sign | positive pulls apart | positive pulls apart | positive pulls apart |
| the same with `-pull` | `-pull F/1000 a b` | `-pull F/2000 a1 b1 F/2000 a2 b2` | |

### Derivatives, and where the options are taken

Gradients and Hessians are exact. `wmean`, `cn`, and `pairs` are functions of pair distances
and are evaluated analytically (`pes::bias::pair_kernel`), with the stress and the strain
Hessian in a cell; the other coordinates and `-orient` go through automatic differentiation
(`AdBias`), with the stress. Every component is also written once over automatic
differentiation, which the analytic path is tested against and which gives the derivatives
in the constants and the third derivatives. Measured for the weighted mean of two
fragments of 50 atoms (2500 pairs, 300 coordinates; one thread, the optimized test build,
`timing_of_a_weighted_mean_of_two_fragments_of_fifty_atoms`): one evaluation with the
Hessian takes 1.8 ms on the analytic path and 22.5 s by automatic differentiation alone
(`-ma`, whose Hessian is summed over pairs of pairs, takes 0.83 s); energy and gradient
alone take 0.63 ms, 115 ms, and 0.18 ms. The constants for `-bias_derivatives` are the
numbers as written: `gamma`, `alpha`, `span`, `n`, `target`, `width`, `min`, `max`, `k`,
`soft`, the two fields of `cut`, `r0`, `r0scale`, `beta`, `ref`, `edge`, `weight`, the force
of `-pull`, `K`, `THETA`, and `soft` of `-orient`. The exponent `p` and the knots of a
schedule are not differentiated and are reported as such.

The three options are taken by every command that takes the other bias options (`optmain`
and the commands built on it, `nebmain`, `ieipmain`, `mdmain`), by the step blocks of the
settings files of `run_autots` and `run_mapper` (`"artificial_force": [...]`,
`"orientation_bias": [...]`, `"pulling_force": [...]`), and from Python
(`Optimizer.add_bias("-pull", ["2.0", "1", "12"])`). For a search that makes such forces
itself, `pes::bias::push::Push` is one force on one coordinate with its term, its line of
text, and its JSON form.

## User-defined bias potentials

### Expressions (`-ubias`, any interface)

```
optmain mol.xyz -ubias "0.15*(dist(1,2) - 1.5*ang)^2" "10*kjmol*exp(-dist([3-5],6)/ang)"
```

An expression gives the energy in Hartree from geometric variables in atomic units (Bohr,
radians), with exact derivatives and periodic cells like the built-in terms.

- Geometry (atoms `3` or groups `[1-3,5]`, entering by their centroids; 1-based):
  `dist(a,b)`, `angle(a,b,c)` (at `b`), `dihedral(a,b,c,d)` (IUPAC sign), `oop(c,a,b,d)`
  (angle of `a` above the plane of `b` and `d` around the center `c`), `x(a)`, `y(a)`, `z(a)`.
- Descriptors (2.4.0): every scalar geometric and steric descriptor of the [descriptor
  catalogue](descriptor_catalogue.md) by its name, a ring or chain as a group in the order of
  its atoms: `homa([1-6])`, `cp_theta([1-6])`, `ring_planarity([1-6])`, `stack_height([1-6],
  [13-18])`, `metal_ring_slip([1-5], 11)`, `cone_angle(1, 2, [2-14])`, `buried_volume(1,
  [2-40])`, `sterimol_b1(1, 7, [7-10])`, ... (Bohr, radians, numbers; default parameters; HOMA,
  Bird's index, the surfaces and the steric ones use the elements of the atoms). Of the
  descriptors of the molecule as a whole four are functions, on a group of atoms with the
  standard atomic weights as masses: `radius_of_gyration([1-20])`, `npr1([1-20])`,
  `npr2([1-20])` (the normalized principal moment ratios) and `asphericity([1-20])`. Their names
  are words of the grammar. The grid-based ones (`buried_volume`, `face_area_up`/`down`,
  `solid_cone_angle`) cost much more than a distance; measured in the test build (opt-level 1)
  for a metal and a ligand of 15 atoms: `buried_volume` 0.7 s for the gradient and 28 s with the
  exact Hessian, `solid_cone_angle` 0.015 s and 0.8 s, `face_area_up` of a benzene ring among 27
  atoms 0.05 s and 4.4 s.
- Operators `+ - * /`, `^` or `**` (right-associative), parentheses.
- Functions `exp ln log sqrt sin cos tan tanh acos abs`, `atan2(y,x)`, `min(a,b)`, `max(a,b)`.
  `tanh` saturates at `+-1` for any argument. A power whose exponent is not a number is
  `exp(p ln b)` for a positive base, the real branch `(-1)^n |b|^p` where the exponent has an
  integer value `n`, and `0` for `0^p` with `p > 0`; anything else has no real value, and the
  evaluation stops with an error that names the operation and its arguments.
- Constants `pi`, unit factors `ang` (Bohr per Angstrom), `deg`, `kjmol`, `kcalmol`, `ev`.
- Variables `it` (optimizer iteration) and `t` (simulated time in a.u. in molecular dynamics).

**Named parameters and coupling terms (2.2.0).** Arguments `name=value` after an expression
are its named parameters: constants that the expression reads by name.

```
optmain mol.xyz -ubias "kc*(dist(1,2)-r1*ang)*(dist(2,3)-r2*ang)" kc=0.05 r1=1.52 r2=1.09
optmain mol.xyz -ubias "ka*(angle(1,2,3)-a0*deg)*(dist(1,2)-r1*ang) + k3*(dist(1,2)-r1*ang)^3" \
    ka=0.02 a0=109.5 r1=1.52 k3=0.01
```

The first is a coupling of two stretches, the second a coupling of a bend with a stretch and
an anharmonic (cubic) stretch: cross terms between coordinates that the built-in harmonic
restraints do not have. The energy has exact derivatives in every named parameter (automatic
differentiation over the positions and the parameters together), so they are constants for
`-bias_derivatives` (below) and can be placeholders of [`run_biasopt`](bias_optimization.md) (`kc={kc}`), fitted to the
data of a species and optimized like the constants of the built-in potentials. A parameter
is in atomic units unless the expression gives it a unit by a factor (`r1*ang`). A name is
letters, digits, and `_` from a letter on, and not a word of the grammar (`pi`, `ang`, `t`,
`dist`, ...). The number of parameters is not limited. The bare numbers inside an expression
stay what they were: fixed, and not found as constants.

### Python callbacks

```python
import numpy as np
import mopt_rs

def wall(positions, cell, iteration, need_hessian):
    x = np.asarray(positions).reshape(-1, 3)
    over = np.maximum(x[:, 2] - 10.0, 0.0)          # Bohr
    g = np.zeros_like(x)
    g[:, 2] = 0.1 * over
    return 0.05 * float(over @ over), g.ravel(), None   # no Hessian: finite differences

print(mopt_rs.check_term(wall, ["Ar"] * 2, [0, 0, 9.0, 0, 0, 11.0]))
# The wall stands at z = 10 Bohr: the structure must not be recentred.
opt = mopt_rs.Optimizer(["Ar"] * 2, [0, 0, 9.0, 0, 0, 11.0], methods=["rsirfo_bfgs"],
                        rigid_body_invariant=False)
opt.add_term("wall", wall)
```

A callable may say what its value depends on besides the positions with two attributes:
`frame` (`"invariant"` for a function of distances and angles, `"translation_only"`, or
`"absolute"`, the default) and `history` (`"static"`, `"iteration_ramp"`, `"time_dependent"`,
or `"stateful"`, the default). An optimizer that removes rigid-body motions (the default
`rigid_body_invariant=True`) takes only terms with `frame = "invariant"` and refuses the
others with their names, because recentring and superposing the structures at every step
would move them in a fixed frame; set `f.frame = "invariant"` on a function of the internal
geometry, or create the optimizer with `rigid_body_invariant=False`.

The callable receives the flat Cartesian positions (Bohr), the lattice vectors (nine numbers,
or `None`), the iteration, and whether a Hessian is needed, and returns the energy (Hartree),
the gradient, and the Hessian or `None` (flat lists or NumPy arrays). Without a Hessian, one is
built from central differences of the gradient (`6N` extra calls). `check_term` runs the same
checks as for the built-in potentials; `check_bias` does so for any option, e.g. an expression.
Built-in options are available from Python with `Optimizer.add_bias("-kp", [...])` and
`evaluate_bias(...)`.

### Rust

A potential that depends on atom positions implements `pes::bias::GeometricBias` (energy
written once over `Scalar`) and is wrapped in `AdBias`, which supplies exact derivatives and
minimum-image geometry; one with auxiliary variables implements `AuxiliaryBias` and is wrapped
in `MicroBias`. Any other term implements `pes::PesTerm` directly. Terms are added with
`GeometryOptimizer::add_term` or placed in a `PesExpr`. To make a potential available as an
option (for example from an embedding program or Python), register a parser with
`cli::bias::BiasRegistry::register("-mybias", "my_bias", parser)`; the parser turns the
option's arguments into `BiasBuilder`s, which build the term for a structure.

## Derivatives in the constants of the bias potentials (`-bias_derivatives`)

`optmain ... -kp 0.002 4.6 1,2 -bias_derivatives` computes, once the optimization has
converged, how the result depends on every constant `p` of the bias options as they are
written: the force constant 0.002 and the distance 4.6 here, the collision energy of `-ma`, the
radius of a wall, the limits of a well (each number of an argument with commas counts on its
own). A number is a constant when the option still reads it after it is moved a little; atom
numbers read only as whole numbers, so they are not constants. The numbers inside the
expression of `-ubias` are not found. A derivative is per unit of the option as it is written:
kJ/mol for the AFIR collision energy, Angstrom for distances, degrees for angles, atomic units
for spring constants (MultiOptPy's unit of each option).

At the converged structure `x*` the run evaluates the Hessian `H` of the whole surface (the
calculator and the bias potentials). For each constant it computes the derivatives of the bias
energy, of its gradient, and of its Hessian, and the second derivatives of the energy in every
pair of constants, and from them the following quantities.

| Quantity | Formula | Meaning |
|---|---|---|
| `dE_bias_dp` | `dE/dp` | derivative of the energy with the bias of the optimized structure (its gradient vanishes at `x*`, so this is the whole change) |
| `dE_unbiased_dp` | `g0 . dx*/dp`, with `dx*/dp = -H^+ dg/dp` | how much the energy without the bias of the optimized structure changes (`g0` is its gradient at `x*`) |
| `largest_atom_shift_angstrom` | largest atom of `dx*/dp` | how far the structure moves per unit |
| `bias_second_derivatives.csv`, first table | `d^2 E / dp dp'` | second derivatives of the bias energy at the fixed structure |
| `bias_second_derivatives.csv`, second table | `d^2 E / dp dp' + dg/dp . dx*/dp'` | second derivatives of the energy with the bias of the optimized structure (the third derivatives of the surface cancel at a stationary point, so this is exact too) |
| `bias_curvature_derivatives.csv` | `v . dH/dp v` for every eigenvector `v` of `H` | how the curvatures of the stationary point change with the constant at the fixed structure |

**The derivatives are exact (2.2.0).** Every bias potential is written once as a function of
the positions and of its constants, and forward-mode automatic differentiation over both gives
`dE/dp`, `dg/dp = d^2 E / dx dp`, `dH/dp = d^3 E / dx dx' dp` (a hyper-dual number over two
coordinates inside a dual number on the constant, `math::ad::Nested`), and `d^2 E / dp dp'`.
AFIR, whose energy is `alpha(gamma) F(x)`, has the closed form. The constants of an option as
written reach the constants of the energy through the factor of a unit (kJ/mol to Hartree,
Angstrom to Bohr, degrees to radians) or the two ends of a ramp; that linear map is read from
the option itself. Up to 2.1.1 the derivatives were central differences of the terms built
again with the constant moved by `1e-4` of its value, the derivatives of the Hessian and the
second derivatives were not available, and `bias_derivatives.csv` had a column `step`, which
is gone.

A written constant that the energy has no derivative in is reported in the log with the reason
and left out of the tables; it is never replaced by a difference:

| Constant | Why |
|---|---|
| the two exponents of `-rpv2`, the multiplicity of `-kdac` | exponents and multiplicities are not differentiated |
| the constants of `-smp` | the bias is relaxed inside, and the constants are not taken through it |
| the constants of `-metad`, `-nrp` | the bias keeps a history or follows the time |

The well depth, the distance, and the cone angle of `-cp`, the well depths and distances of
the Lennard-Jones potentials (`-rp`, `-rpv2`, `-rpg`, with the combination rules of the atoms
inside the energy), the well depths, semi-axes and distances of `-aerp` and `-aerpv2` (with the
response of the rotation that is relaxed inside), the limits of the wells, and the coordinates of the fixed points of
`-vpp`, `-fp`, and `-vpwp` all have exact derivatives.

The Hessian *of the optimized structure* changes by `sum_i dH/dx_i dx_i*/dp` in addition to
`dH/dp`; that part needs the third derivatives of the whole surface, so
`bias_curvature_derivatives.csv` is the change at the fixed structure. `run_biasopt` takes
that part into the derivative of a free energy when it is asked to and the calculator has
analytic third derivatives ([bias_optimization.md](bias_optimization.md), derivation 5).

The rigid motions are taken out where the surface does not depend on them, and the directions
of constraints (`-fix`, `-pc`, `-gfix`, `-uc`) are taken out, with the Hessian of the
Lagrangian. The table is `bias_derivatives.csv` in the run directory, and the log has the same
lines. `bias_derivatives_iterations.csv` has `dE_bias/dp` of every constant at every
iteration (MultiOptPy prints `dE_bias_pot/d_param` of every bias at every iteration; here it
needs no extra evaluation of the calculator, since the bias terms are evaluated alone). The response is linear: near a constant where the minimum disappears, the smallest
curvature (in the last column) becomes small and the response grows without bound.

`-bias_derivatives` needs a fixed cell (not `-vc`) and the whole surface (not ONIOM
microiterations yet). From Rust the parts are `pes::bias_response` (the derivatives and the
response for any terms) and `cli::bias_constants` (the constants of the options). From Python,
`mopt_rs._core.bias_constant_derivatives(option, args, symbols, positions_bohr, hessian=...,
unbiased_gradient=..., removed=...)` gives the same per constant for one option at any
structure (with a Hessian and the gradient without the bias, the response too).

`tests/cli_bias_derivatives.rs` checks it against whole optimizations. It optimizes two argon
atoms (`lj`) with a spring `-kp 0.002 4.6 1,2` again at each constant moved up and down, and
compares the differences of the energies with and without the bias and of the distance with
the reported derivatives.

| Constant | Quantity | Reported (Hartree per unit) | Re-optimized |
|---|---|---|---|
| distance 4.6 Angstrom | `dE/dp` | 2.226068e-4 | 2.226067e-4 |
| distance 4.6 Angstrom | `dE0/dp` | 2.287054e-4 | 2.287053e-4 |
| force constant 0.002 | `dE/dp` | 1.734559e-3 | 1.734742e-3 |
| force constant 0.002 | `dE0/dp` | 3.564160e-3 | 3.564546e-3 |

The re-optimized side moves the force constant by 1 % in each direction, so its own error is
about 1e-4 of the value.
