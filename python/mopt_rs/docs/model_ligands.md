# Model ligands (experimental)

```{warning}
Model ligands are experimental. They work for some reactions and fail for others, and their error is
often as large as the differences between the ligands ([Limits](#limits)). Calculate the real ligands
that a model recommends before you believe the recommendation.
```

A model ligand keeps the donor atom of a ligand and replaces every substituent by one model atom of
the built-in g-xTB and one soft body. Eight numbers describe a substituent, so a ligand can be varied
continuously: mopt-rs can look for the numbers that make a barrier lowest and name the real ligands
that come closest. The calculations are done with the built-in g-xTB (`-os gxtb`) and
[`run_biasopt`](bias_optimization.md).

| Step | Question | Stage | You give | You get |
|---|---|---|---|---|
| 1 | what is the model of my reaction? | | structures with PH3-like ligands | |
| 2 | which numbers belong to a real ligand? | `learn` | a structure of each ligand | `species_parameters.csv` |
| 3 | which known ligand is best? | `match` | the structures of 1, a table | a ranking on the page `biasopt_report.html` |
| 4 | in which direction should a ligand change? | `optimize` | the same | the course of the numbers, and the nearest known ligands |

Step 2 can be left out for the 24 phosphines that are built in (`builtin:phosphines`):

| Substituents | Names in the table |
|---|---|
| alkyl | PMe3, PEt3, PiPr3, PtBu3, PCy3, PCyp3, PiBu3 |
| phenyl; with a group in the para position: CH3, F, Cl, CF3, OCH3, N(CH3)2 | PPh3; PpTol3, PpF3, PpCl3, PpCF33, PPMP3, PpNMe23 |
| 2-tolyl, 3,5-xylyl, 1-naphthyl, pentafluorophenyl, 2-furyl | PoTol3, PXyl3, PNap3, PC6F53, PFur3 |
| fluorine, CF3, methoxy, isopropoxy, dimethylamino | PF3, PCF33, POMe3, POiPr3, PNMe23 |

Benzyl was tried as well and is left out: the shape of its body ran to the limit of the search, so its numbers
mean nothing.

The example `examples/quickstart/model_ligand` has all files used below: the oxidative addition of
chlorobenzene to Pd(PR3).

## How to use it

### 1. Prepare the structures

Write the stationary points of the reaction (for a barrier: the complex before it and the
transition state) with a hydrogen atom in the place of each substituent, e.g. PH3 for PR3. The
transition state with PH3 is a good start. A structure with a real ligand can be used too:
`"cut": {"donors": "2"}` at a structure replaces the substituents of atom 2 by model atoms when the
file is read.

Note the numbers of the donor atom and of its three model atoms (from 1 on). They should be the same
in all files; in the example P is atom 2 and the model atoms are 3, 4, and 5.

### 2. Find the parameters of your own ligands (`learn`)

```json
{
  "optmain": ["-os", "gxtb", "-ns", "300"],
  "model_ligand": {"ligands": {"PMe3": "PMe3.xyz", "PF3": "PF3.xyz"}}
}
```

```bash
run_biasopt learn.json --stage learn -o ligands
```

The structure of the free ligand is all that is needed. The result is
`ligands/species_parameters.csv`, one row per ligand; `species_parameters_left_out.csv` has the
parameters found without a part of the data each, for the expected error. A later run into the
same directory adds ligands to the table. Look at `ligand_<name>/species_fit.csv` (electronic part),
`inert_probes.csv` and `steric_fit.csv` (bulk) for how well a ligand is described.

| Key of `model_ligand` | Content | Default |
|---|---|---|
| `ligands` | name to a file, or to `{"file", "donor", "bonds", "distance"}` | required |
| `donor` | number of the donor atom | found from the structure |
| `bonds` | the bonds to cut, `["1,2", "1,6"]` | the bonds of the donor atom to substituents (no hydrogen atom, no metal) |
| `distance` | donor to model atom (Angstrom) | sum of the covalent radii (P: 1.42) |
| `probes` | the complexes the electronic part is fitted to; `PdCl2L` in the list adds `crowding` | `AuCl`, `NiCO3`, `Pd`, `BH3` |
| `parameters` | the parameters of the model atoms | `level`, `potential` |
| `sterics` | `soft` (soft bodies), `none`, or the ovoid potentials `sphere`, `spheroid`, `ovoid` | `soft` |
| `inert`, `directions` | the inert probes (an atom, or `CH4`) and the number of rays from every bond | `["Kr", "CH4"]`, 40 (ovoid potentials: `Ar`, 60) |
| `ratio`, `flat` | the shape of the soft bodies where it is not to be fitted (`1` and `1`: spheres) | the best of a sphere, an ellipsoid and a flat ellipsoid |

### 3. Ask for a recommendation (`match`)

```json
{
  "title": "Oxidative addition of PhCl to Pd(PR3)",
  "optmain": ["-os", "gxtb", "-ns", "200"],
  "structures": {
    "pre": "pre.xyz",
    "ts": {"file": "ts.xyz", "saddle_order": 1, "optmain": ["-order", "1", "-fc", "5"]}
  },
  "caps": [{"atoms": "3-5", "level": "{level}", "potential": "{potential}"}],
  "bias": [
    "-softbody", "{attraction}", "{repulsion}", "0", "0", "2.5", "{ratio}", "{flat}", "2,3", "4,5", "0",
    "-softbody", "{attraction}", "{repulsion}", "0", "0", "2.5", "{ratio}", "{flat}", "2,4", "3,5", "0",
    "-softbody", "{attraction}", "{repulsion}", "0", "0", "2.5", "{ratio}", "{flat}", "2,5", "3,4", "0"
  ],
  "parameters": {"level": {"value": 0.069}, "potential": {"value": 0.051},
                 "attraction": {"value": 3.9}, "repulsion": {"value": 52.0},
                 "ratio": {"value": 1.0}, "flat": {"value": 1.0}},
  "objective": "(E_ts - E_pre)/kcalmol",
  "match": {"table": "builtin:phosphines", "by": "objective",
            "expected_error": "1.90 + 3.68*spread",
            "max_error": 2.5, "drop_uncertain": true}
}
```

```bash
run_biasopt settings.json --stage match -o result
```

`title` is the heading of the page. The names of the structures are free. `E_pre` is the energy of the structure called `pre` (here the
pi complex before the reaction), `E_ts` that of the transition state; their difference is the
barrier. Each `-softbody` group is one substituent: attraction, repulsion, attraction to a vacant
site, crowding, distance of the body from the donor atom, ratio of its axes, flatness, `donor,model atom`, the other
atoms of the ligand (they do not feel the body), and the metal atoms with a vacant site (`0`: none).

For your own table give its file as `table`. A ligand whose substituents differ can be ranked as
well: give every substituent its own parameters (`{level_a}`, `{level_b}`, ...) and a table with
these columns.

### 4. Optimize the parameters (`optimize`)

Add to the same file

```json
"optimizer": {"domain": "builtin:phosphines", "max_displacement": 1.5,
              "tolerance": 1e-3, "mu_min": 1e-4, "max_evaluations": 60}
```

and run `run_biasopt settings.json --stage optimize -o result`. Give `domain`: without it the
parameters run to values that no ligand has. With it barrier functions keep them in the region of the
known ligands ([bias_optimization.md](bias_optimization.md)). The result is a direction, not a molecule;
the known ligands nearest to it are listed on the page.

### 5. Use a model ligand in any calculation (`-mlig`)

`optmain`, `nebmain`, `ircmain`, `freqmain`, `ieipmain`, `mdmain`, `confsearch`, `relaxedscan`,
`orientsearch`, `etmain`, `run_autots` and `run_mapper` take a model ligand by its name:

```bash
optmain pre.xyz -os gxtb -mlig PMe3 2,3-5
optmain dimer.xyz -os gxtb -mlig PPh3 2,3-5 PPh3 6,7-9
optmain pre.xyz -os gxtb -mlig ligands/species_parameters.csv:PXyl3 2,3-5
```

A name is followed by the donor atom and its model atoms (hydrogen atoms in the structure). The name is
one of the built-in table, or `TABLE.csv:NAME` for a table that `learn` wrote. `-mlig` stands for the
options `-calc_opt caps=...` and `-softbody ...` with the numbers of the table, and can be used beside them.
`metal=1` behind the atoms names a metal atom that may have a vacant site. Two names with the
same donor atom are mixed substituents: `-mlig PMe3 2,3-4 PPh3 2,5` is PMe2Ph.

A ligand with two or three donor atoms is given donor by donor, and its bridge stays as real atoms.
`own=ATOMS` names the atoms of the bridge, so that the bodies do not act on their own ligand:

```bash
# (Me2P-CH2CH2-PMe2)M: phosphorus 2 and 3, their model atoms 4-5 and 6-7, the bridge 8-13
optmain chelate.xyz -os gxtb -mlig PMe3 2,4-5 metal=1 own=8-13 PMe3 3,6-7 metal=1 own=8-13
```

Without `own=` the bodies push the bridge away as if it were another ligand; the log warns of it. The parameters
come from monodentate ligands. In the elimination of ethane from (R2P-CH2CH2-PR2)Pd(CH3)2 the barriers are 36.0,
38.3 and 37.0 kcal/mol for R = Me, Ph and iPr, and 39.7, 37.5 and 42.6 with the real ligands (34.4 for R = H):
the model does not reproduce their order.

In a settings file:

```json
{"othersoft": "gxtb", "model_ligand": ["PMe3", "2,3-5"]}
```

In `run_autots` and `run_mapper` the block `shared_settings` has the key for every step:

```json
{
  "shared_settings": {"model_ligand": ["PMe3", "2,3-5"]},
  "step1_settings": {"othersoft": "gxtb"}
}
```

The artificial forces of `run_mapper` do not push the model atoms (name them in `active_atoms` if you want that).

A calculator other than the built-in g-xTB, and ONIOM layers, are refused with the reason. The real ligand is
not calculated: the energies are those of the model. `moledit pre.xyz -mlig PMe3 2,3-5` shows the bodies.

### Reading `biasopt_report.html`

- *Warnings* on top: what holds the parameters, and stationary points that became one.
- *The recommendation*: the ligands in their order; the bars are the expected errors. Ligands whose bars
  overlap are not distinguished by the model. Those that were left out are listed with the reason.
- *The charts*: the objective and every parameter at each accepted point. A parameter that stops at
  the end of its range is held there by the barriers: the real optimum lies outside the known ligands.
- *What the names mean*: `E_`, `E0_`, and the other quantities.

## Specification

Each substituent R of a ligand is two things on the axis of its bond.

**A model atom**, in the place of the first atom of R, at the sum of the covalent radii from the donor
atom (1.42 Angstrom from P). It is a hydrogen atom of g-xTB, with one electron and the basis functions of hydrogen, with

| Parameter | Unit | What it changes |
|---|---|---|
| `level` | Hartree | the self-energies of its shells: electron-donating substituents are positive, withdrawing ones negative |
| `potential` | Hartree | its first-order potential: its charge |

With both zero it is a hydrogen atom exactly.

The model atom sits next to the donor atom and has the size of a hydrogen atom: by itself it repels almost
nothing where the substituent is. At 0.75 times the sum of the van der Waals radii a krypton atom
meets +2.2 to +5.6 kcal/mol at the real phosphines and -0.7 to +0.3 at the model atoms (PF3: 4.6 and 1.4).

**A soft body**, 2.5 Angstrom from the donor atom, with four strengths, none of them negative, and a
shape. `r` is the distance from its centre.

| Parameter | Unit | Energy | What it stands for |
|---|---|---|---|
| `attraction` q | carbon atoms | `-q sqrt(C6_C C6_a)/r^6 * 1/(1 + 6 (r/(c R))^-14)` with every atom `a` outside the ligand; `q q'` with the bodies of another ligand | the dispersion of R |
| `repulsion` A | kJ/mol | `A exp(-(r - R_a)/rho)` | the volume of R |
| `agostic` G | kJ/mol | `-G v (1 - prod_i (1 - g_i))`, `g_i = 1/(1 + exp((r_i - r0)/s))` | C-H bonds that a metal with a vacant site binds, one bond to a site |
| `crowding` b | (kJ/mol)^(1/2) | `b b' exp(-(r - r1)/t)` between the bodies of two ligands | strain of ligands side by side |

The shape is an ellipsoid with the volume of a sphere of 2 Angstrom. `ratio` `k` (0.45 to 3) is its axis along
the bond over the mean one across it, `flat` `f` (1 to 3) the ratio of the two across it:

- along the bond `a = 2 k^(2/3)`, wide side `b1 = 2 k^(-1/3) f^(1/2)`, thin side `b2 = 2 k^(-1/3) f^(-1/2)` Angstrom.
  `k = f = 1` is a sphere, `f = 1` an ellipsoid round about its bond;
- repulsion and crowding count `r` from its surface;
- the attraction is that of dispersion centres spread evenly in it. In the direction `n` it is multiplied by
  `z + (1 + z^2)^(1/2)`, `z = 24 / (5 r^2) sum_i a_i^2 (n_i^2 - 1/3)`. This is `1 + z` to first order (the second-order term of the
  mean of `|r - s|^-6` over an ellipsoid; its part without a direction belongs to `attraction`) and never
  changes the sign.

One model atom does not say how its substituent is turned about the bond. The energy of a flat body is therefore
the free energy of this turn, `-RT ln <exp(-E/RT)>` over 16 even angles at 298.15 K: the body turns its face to
where there is room. Nothing is minimized inside and no direction is chosen, so the energy and all its
derivatives are smooth. The energy that a real substituent needs to turn is not in it. Between two ligands a
flat body counts as round about its bond.

`C6` are those of the free atoms of D3, `R` is the van der Waals distance of UFF and `R_a` its half.
`v` falls from one to zero as the coordination number of the metal goes from three to four. This is
meant for square planar d8 metals; it was fitted at Rh(I) and is too strong at three-coordinate Pd(II):
leave it out (`0`) at palladium. All terms are smooth and have exact derivatives in the positions
and in the parameters, so optimizations, Hessians, and transition states work as for any other
molecule. Compare electronic energies, not free energies ([Limits](#limits)).

The three substituents of a ligand get the same parameters. The model covers donor atoms with a lone
pair and single bonds to their substituents: phosphines, phosphites, aminophosphines, arsines (error of the
barrier below with AsMe3, AsEt3, and AsPh3 0.8 kcal/mol); of the amines only NMe3 could be fitted.

## How the parameters are determined

**Per ligand**, from the ligand and its small complexes and from no reaction (`learn` does all of it):

1. the real ligand and its complexes with AuCl, Ni(CO)3, Pd, BH3, RhCl(CO)2 and RhCl(CO) are
   optimized from the structure that is given. **Give the conformer of lowest energy**: `learn` does
   not look for it, and the numbers depend on it. For the built-in table the conformers of the twelve
   flexible phosphines were searched with `confsearch` (turns about the bonds, g-xTB, the usual
   convergence criteria), and six ligands were determined again from a lower one (PEt3, P(cyclopentyl)3,
   PCy3, P(OMe)3, P(O-iPr)3, P(1-naphthyl)3; the first structures lay up to 5.8 kcal/mol higher);
2. `level` and `potential` are fitted by least squares, from zero, with the structures held fixed and exact
   derivatives, to the energy of the lone pair (weight 100 per eV^2) and to the interaction energies
   with the first four (weight 1 per (kcal/mol)^2). The dispersion between the substituents and the
   metal is taken out before, or bulk would be fitted as donation;
3. an inert probe, krypton and methane, moves along rays from far to near (1.7 to 0.75 times the
   sum of the van der Waals radii) towards the substituents of the free ligand, on the side where the metal
   sits: 40 rays from every bond, of which those are kept that leave the ligand within 5 Angstrom of
   the metal. What the real ligand does there and the model atoms do not is where attraction and
   repulsion are told apart. No reaction and no metal is involved;
4. the **attraction first**: `attraction` is fitted to the far places alone (1.4 and 1.7 times the sum
   of the radii), and there to the D3 dispersion energy of the probe with the real ligand less that with its
   model atoms. It is fixed then;
5. the **repulsion after it**: `repulsion` and `agostic` (which RhCl(CO) alone tells) are fitted to what is
   left at the near places (up to 1.05 times the sum) and in the six complexes, least squares, no negative strength. Every kind
   of data counts by the inverse square of what the best bodies leave of it (maximum likelihood: 0.45
   kcal/mol for a ray, 2.5 for a complex), each ray once, and a place where the probe is pushed hard less
   (a half at 2 kcal/mol);
6. the shape, one for both terms because they belong to the same substituent, is the one with the least sum of
   squares over all data when steps 4 and 5 are done with it. A sphere, an ellipsoid and a flat ellipsoid
   are tried, and one with more numbers is taken only if it earns them (Akaike's criterion: the sum of
   squares over the variances has to fall by two for each; `steric_shapes.csv` has all three). The turn is
   known: the wide side is the direction across the bond in which the atoms of the real substituent reach
   furthest;
7. with `PdCl2L` in `probes`, what is still missing in cis-PdCl2 with two of the ligands gives
   `crowding`.

The log gives how much the numbers change when a quarter of the rays or one complex is left out.

**Why the two are not fitted together.** Two parameters are not two measurements: near the substituent
attraction and repulsion nearly cancel, and a fit to all data at once finds their difference and leaves how
much there is of each open. It can then drift to one side, up to no repulsion at all. The far places have no
repulsion, and what the model atoms lack there is dispersion: over the 25 phosphines the difference
of the g-xTB energies and the D3 dispersion agree within 15 %, but for P(CF3)3 (19 %) and PF3, where both are below
0.04 kcal/mol (at 1.4 times the radii, kcal/mol: PPh3 -0.280 and
-0.287, PCy3 -0.327 and -0.336, PtBu3 -0.247 and -0.254).

**Is dispersion counted twice?** No. The hydrogen basis of the model atoms brings its own dispersion with g-xTB, and
the bodies are fitted to the difference to the real ligand, so that part is taken off; the same difference
is taken from the interaction energies before `level` and `potential` are fitted; and a body does not act on
the atoms of its own ligand. Mean energies of the probes at 1.4 times the radii, 25 phosphines: real ligand
-0.33 kcal/mol, model atoms and bodies together -0.21 (at 1.7 times: -0.12 and -0.10). The sum is too weak
rather than too strong: one body stands for a spread group of atoms, its repulsion has to be soft, and the tail of that reaches
out to there.

**Which shape?** The three shapes were given the same data, weights and criterion for 25 phosphines, and then
tested on data that no fit had seen (error against the real ligands, root mean square, kcal/mol). This comparison
was made with attraction and repulsion fitted together; the last row is the built-in table, with the attraction
determined first:

| Bodies | 71 energies of complexes | 62 barriers of seven steps |
|---|---|---|
| spheres | 3.30 | (one transition state was not found) |
| ellipsoids | 3.25 | 2.47 |
| flat ellipsoids | 3.26 | 2.50 |
| the shape chosen for each ligand | 3.27 | 2.47 |
| no bodies | 5.23 | |
| the built-in table | 3.49 | 2.48 |

They are equally good. Towards inert probes alone the flat ellipsoid is the better picture of a phenyl group
(half axes 3.4, 1.9 and 1.2 Angstrom), but with the complexes in the fit the advantage is gone. The table that is
built in has the chosen shapes: 14 ellipsoids, 8 spheres and two flat ellipsoids (P(o-tolyl)3 and
P(1-naphthyl)3).

**How many independent axes?** Principal components of the responses of 24 phosphines, taken from the calculations
of the real ligands without any model (an axis counts if its share is above that of shuffled data in 95 %):

| Data | Axes above chance | Share of 1, 2, 3 axes |
|---|---|---|
| electronic: lone pair and four probe complexes | 1 | 60, 79, 91 % |
| bulk: the energy of krypton on the side of the metal | 2 | 75 % with two |
| the numbers of the built-in table (`level`, `potential`, `attraction`, `repulsion`, `agostic`, `ratio`) | 1 | 49, 70, 85 % |

So most of what distinguishes these ligands is one electronic and one or two steric axes, and the few numbers
of a model ligand are a fair compression. `attraction` and `repulsion` go together in these
ligands; they stay two numbers because they are two different physical terms, and
a correlation within 24 ligands is no reason to tie them.

**Is g-xTB good enough for the probes?** Two points were checked.

- *Far away*: with the charges of the basis as they are, g-xTB attracts small closed-shell molecules at 6
  to 10 Angstrom ([calculators.md](calculators.md), "Molecules side by side"). The probes are therefore
  calculated with the charges closed within ligand and probe (`eeqbc=fragment`).
- *Pushed in*: PMe3 and a probe on a ray towards it, kcal/mol; the reference is MP2/heavy-aug-cc-pVTZ with the
  counterpoise correction (without it the repulsion is up to 1.5 kcal/mol too small):

| Distance / sum of radii | Kr: g-xTB | GFN2-xTB | MP2 | CH4: g-xTB | GFN2-xTB | MP2 | Ar: g-xTB | GFN2-xTB | MP2 |
|---|---|---|---|---|---|---|---|---|---|
| 0.75 | 11.2 | 10.0 | 9.9 | 3.6 | 4.1 | 3.7 | 4.5 | 6.1 | 5.7 |
| 0.85 | 2.0 | 1.8 | 2.0 | 0.2 | 0.5 | 0.4 | 0.1 | 0.8 | 0.9 |
| 0.95 | -0.5 | -0.4 | -0.2 | -0.7 | -0.6 | -0.6 | -0.8 | -0.4 | -0.3 |
| 1.05 | -0.8 | -0.8 | -0.6 | -0.9 | -0.8 | -0.7 | -0.7 | -0.6 | -0.5 |

Krypton and methane are the probes because g-xTB describes them; argon it repels too little.

**The constants that all ligands share** were found once, from g-xTB energies of small complexes of
nine phosphines (PMe3, PEt3, PiPr3, PtBu3, PCy3, PPh3, P(OMe)3, P(CF3)3, PF3), and are not fitted
again. The rule: among the values whose error is within 5 % of the least one, each complex
predicted without itself, the one that gives the smoothest energy.

| Constant | Value | Data | Error (kcal/mol, root mean square) |
|---|---|---|---|
| `s`, `r0` of the attraction to a vacant site | 0.15, 3.7 Angstrom | the probes, and RhCl(CO)L with the ligand tilted by -6 to 18 degrees (4 ligands) | probes 3.26, tilted 4.55; least of all pairs of values (widths from 0.1 to 0.3): 3.29, 4.20 |
| `c`, damping of the attraction | 0.8 | the probes | 3.34; 0.6: 3.22, 0.85: 3.47 |
| `t`, decay of the crowding | 1.2 Angstrom | cis-PdCl2L2 with the ligands moved together (5 ligands) | 1.56; 0.8: 1.60, 1.0: 1.54, 1.5: 1.63 |
| coordination number of a full metal | 4 | the probes (error of the fit) | 1.81; 3: 3.24, 5: above 2.7 |
| distance of the body, `rho` | 2.5, 0.65 Angstrom | the rays of 25 phosphines, each quarter predicted without itself (sum of squares over the variances) | 1312; `rho` 0.5: 1354, 0.6: 1309, 0.8: 1371; distance 2.0: 1373, 3.0: 1337 |
| `r1` | 4 Angstrom | only sets the unit of `crowding` | |

What stays a choice: the form of the terms, the place of the bodies on the axes of the bonds, which
metals are named as d8, and the grid of the values that were tried (with widths `s` down to 0.05 Angstrom
the same rule gives 0.10).

## Reliability

**The error to be expected.** `spread` of the ranking is the jackknife standard error of the
prediction: how far it moves with the probes the strengths were fitted to. On 71 energies of the
nine phosphines that no fit had seen, with the table before its redetermination (mean error 2.6 kcal/mol, median 2.0) the error follows, in
kcal/mol, `1.90 + 3.68*spread`. This is a weak correlation and not an explanation
(rank correlation 0.22 for ligands left out of its fit). Given as `expected_error` of `match` it marks or
leaves out the ligands that are predicted least reliably.

**Against real ligands**: 76 barriers of seven elementary steps at Pd(PR3) (built-in g-xTB for both, model structures
optimized, the built-in table, nothing fitted to barriers; kcal/mol). The real ligands are in the lowest conformers
found, but for five of the 13 of the oxidative addition (PEt3, P(OMe)3, PCyp3, PCy3, P(O-iPr)3), which are still in earlier ones.
"First" is the ligand the model ranks first, "lowest" the best real one, each with its real barrier:

| Step | Ligands | Hydrogen, rms error | Model atoms alone | Complete model | Rank correlation | First by the model | Lowest real |
|---|---|---|---|---|---|---|---|
| oxidative addition of PhCl | 13 | 1.81 | 1.41 | 1.29 | 0.6 | P(O-iPr)3 12.7 | PCyp3 12.0 |
| reductive elimination of C2H6 | 11 | 4.66 | 3.32 | 3.52 | 0.4 | P(CF3)3 10.9 | P(CF3)3 10.9 |
| reductive elimination of CH4 | 11 | 2.22 | 1.41 | 1.57 | 0.3 | P(CF3)3 -0.4 | P(CF3)3 -0.4 |
| insertion of CO | 10 | 3.69 | 3.70 | 3.60 | 0.7 | P(CF3)3 20.2 | P(t-Bu)3 16.1 |
| insertion of C2H4 | 11 | 1.73 | 1.06 | 1.72 | 0.5 | P(CF3)3 2.5 | P(CF3)3 2.5 |
| beta-hydride elimination | 9 | 2.39 | 2.32 | 2.13 | 0.9 | PCy3 3.1 | PPh3 -0.6 |
| transmetalation from boron | 11 | 1.35 | 0.59 | 0.75 | 0.6 | P(CF3)3 2.4 | P(CF3)3 2.4 |
| all | 76 | 2.8 | 2.2 | 2.3 | | | |

The model is somewhat better than hydrogen, and the bodies add nothing on the whole. The rank correlations look better than
the ranking is: see [Limits](#limits).

**Where `optimize` leads in these steps.** Objective: the lowest barrier; start: the mean of the 13 phosphines; domain: these 13.
These runs were made with the table before the redetermination from the lowest conformers and were not repeated; they show the
directions, not numbers to rely on (kcal/mol):

| Step | Barrier, start to end | `level` | `potential` | `attraction` | `repulsion` |
|---|---|---|---|---|---|
| start (all) | | 0.084 | 0.060 | 1.68 | 10.3 |
| oxidative addition of PhCl | 14.1 to 9.4 | 0.197 | 0.034 | 3.33 | 0 |
| reductive elimination of C2H6 | 18.3 to 10.0 | -0.179 | 0.190 | 1.00 | 42 |
| reductive elimination of CH4 | 2.6 to 0 | -0.143 | 0.175 | 0.72 | 22 |
| insertion of CO | 25.3 to 21.7 | -0.174 | 0.133 | 1.11 | 51 |
| insertion of C2H4 | 3.5 to 2.1 | -0.078 | 0.186 | 2.08 | 46 |
| beta-hydride elimination | 3.9 to 1.9 | 0.203 | 0 | 3.31 | 0 |
| transmetalation from boron | 4.8 to 1.9 | -0.195 | 0.190 | 0.70 | 38 |

Electron-donating ligands favour the oxidative addition and the beta-hydride elimination, electron-withdrawing ones the
other steps. The end of every run but one is held by the domain. The exception is the elimination of CH4, whose
transition state ran into the reactant: its barrier vanished (the page warns of it), and the end is one of many points
without a barrier.

**A step with an optimum in the middle.** In the Pd-catalysed methoxycarbonylation of propylene with
P(4-X-C6H4)3 the measured conversion has a maximum at X = F (97.1 %; Cl 91.9 %, CF3 2.7 %; *Commun. Chem.*
2026, doi:10.1038/s42004-026-02091-7). The barrier of the methanolysis of the acyl complex, which the paper takes as
rate-determining (kcal/mol; g-xTB electronic energies, literature B3LYP with a solvent):

| X | OCH3 | CH3 | H | F | Cl | CF3 |
|---|---|---|---|---|---|---|
| model | 52.9 | 52.8 | 51.1 | 49.3 | 49.1 | 45.2 |
| real ligand | 52.7 | 49.7 | 51.2 | 50.4 | 50.0 | 47.3 |
| literature | | | 33.9 | 33.4 | | |

The numbers of the real ligands are preliminary: none of the six reactants had converged after 300 iterations (their
energies still fell by 0.1 to 1.0 kcal/mol in the last ten), nor had the transition states of OCH3, CH3 and CF3.
Model and real ligand agree that the barrier falls from OCH3 to CF3, with CH3 out of line, and the literature
has F below H as well. A barrier that falls all the way gives no maximum: this step alone explains the donor side
of it and not the loss of the activity with CF3, and a recommendation by it would name the wrong ligand. A
model ligand finds an optimum in the middle only from an objective that contains the step that limits the other side.

## Limits

**The error is as large as many of the differences.** For the barriers above the error of a model ligand is 1
to 3 kcal/mol, more for the insertion of CO, and real phosphines often differ by less. The rank
correlation within a step is moderate. A ranking is a list of candidates to calculate, not a result.

**Ordinary phosphines are hardly ranked.** In 76 barriers of seven steps, two ligands of one step stand in the
right order in 72 % of the pairs, but this is owed to PF3 and P(CF3)3, which every step tells from the
others: the model has 98 % of the pairs right that it puts more than 2 kcal/mol apart (84 of 87), and nearly
all of them contain one of the two. Among the other ligands it is 59 % (131 of 221 pairs; 50 % is chance),
also where the model puts them more than 1 kcal/mol apart. The model tells strongly electron-withdrawing
ligands from donating ones; for a choice among alkyl, aryl and alkoxy phosphines calculate the real ligands.

**The bodies add little to barriers.** They are needed for the interaction with inert probes and with complexes
that were in no fit, but in the seven steps the electronic part alone (`level` and `potential`) is about as
good. Where a barrier is ruled by bulk, the model sees only a part of the effect:

- the insertion of CO is not described, and its ranking is not to be used: the real barriers span 13.5
  kcal/mol, those of the model 2.0. With P(t-Bu)3 the real barrier is the lowest (16.1; 25.2 with PMe3), and
  the model puts it at 24.7 (the reaction energy of this real ligand is out of line with those of
  the others, so that its number is uncertain too);
- the reductive elimination of C2H6 is too easy by up to 6 kcal/mol with PCy3, P(t-Bu)3 and P(i-Pr)3;
- the ethylene complexes of Rh are bound wrongly with bulky ligands.

**One structure per ligand.** The numbers belong to one conformer. PCy3 with two of its rings axial, 0.6 kcal/mol
above the all-equatorial conformer, gives an attraction of 10.1 and a repulsion of 195 instead of 5.2 and
61. A ligand that takes another conformer in the reaction is outside of the model, and so is the energy
and the entropy of its conformers.

**One body on the axis of each bond.** Groups whose atoms lie beside that axis (isobutyl, isopropoxy,
1-naphthyl) are described less well.

**Attraction and repulsion are uncertain one by one.** They nearly cancel close to the substituent. Without a
quarter of the data the repulsion of P(O-iPr)3 (5 kJ/mol) moves by 7 and that of P(1-naphthyl)3 (144) by 103.
Do not read a single number as a property of the ligand, and do not compare them between ligands.

**What a substituent does as a molecule is missing**: binding to the metal by an arene, an oxygen or a C-H bond
(but for the attraction to a vacant site of square planar d8 metals, which was fitted at Rh(I) and is too
strong at Pd(II)), cyclometalation, hydrogen bonds, and every reaction of the ligand itself.

**Chelating ligands.** With `own=` a model ligand can have two or three donor atoms on a real backbone, but the
order of the ligands is not reproduced where it was tested: the barrier of the reductive elimination of
C2H6 from (R2P-CH2CH2-PR2)Pd(CH3)2 is 39.7, 37.5 and 42.6 kcal/mol with real R = CH3, C6H5 and i-C3H7,
and 37.2, 38.7 and 37.0 with their models. `optimize` for the lowest barrier of this step (the four substituents alike, the
domain of the 24 phosphines) went from 34.9 to 20.8 kcal/mol, 13.5 of the 14.1 by the electronic part, and stopped at
the largest number of evaluations (60): further steps led to another transition state. The nearest known ligand and the first
of the ranking is P(CF3)2-CH2CH2-P(CF3)2 (20.3), before C6F5 (22.3) and F (22.8); the real ligands of these were not calculated. As
with one donor atom this says that electron-withdrawing substituents make the step easy, and nothing about bulk.
With three donor atoms, HP(CH2CH2-PR2)2 on Rh+, the models change
the binding energies too little (kcal/mol, g-xTB, one conformer of each real ligand):

| R | CO: real | model | N2: real | model | C2H4: real | model |
|---|---|---|---|---|---|---|
| H | 42.0 | | 20.4 | | 35.5 | |
| CH3 | 44.3 | 42.4 | 22.0 | 20.3 | 36.7 | 35.2 |
| C2H5 | 44.9 | 42.5 | 22.2 | 20.3 | 40.0 | 35.3 |
| i-C3H7 | 45.2 | 42.6 | 22.3 | 20.5 | 38.6 | 34.5 |
| C6H5 | 43.7 | 42.7 | 20.5 | 20.4 | 38.9 | 35.1 |
| cyclohexyl | 42.4 | 43.4 | 19.3 | 20.9 | 36.1 | 36.2 |

**The reference is g-xTB**, in the gas phase, not an experiment and not a better method: an error of g-xTB for the
real ligand is in the model too. At short distances it was compared with
GFN2-xTB and MP2 (the table of the probes above), not with coupled-cluster or density functional calculations.

**Electronic energies only, no free energies.** A model atom has the mass of a hydrogen atom, a soft body
has none, and the vibrations, the rotation and the conformers of the real substituent do not exist in the model. An
enthalpy, an entropy or a free energy of a structure with model atoms is therefore not that of the real
ligand, and how much of the error cancels between two structures is not known: a substituent that is
held in a transition state loses entropy that the model never had. `optmain -freq` and `freqmain`
still find the vibrations of the model (they tell a minimum from a transition state) and warn;
`run_biasopt` refuses `free_energy` with model atoms.

**Numbers found by `optimize` need not belong to any ligand.** Without a `domain` they leave the region in
which the model was tested; the nearest ligand of the table can be far away (the page gives the distance).

**Ligands that were tested**: the 24 phosphines of the table, three arsines and NMe3. Other donor atoms, donors
with double bonds (pyridines, phosphinines, imines), carbenes and anionic ligands are not covered.

## How the sterics could be improved

Nothing in this section is implemented or tested. It lists what the results above point to, in the order in which it
should be tried.

1. **Find out what is missing before changing the model.** Take the structures with the real ligands, put the model
   atoms in without optimizing, and split each barrier into the electronic part, the contacts of the substituents
   with the rest, and the strain of the ligand and of the complex. Only this tells whether the bodies are too weak, in the wrong
   place, or whether the strain is what is not described (with P(t-Bu)3 the Pd-P bond of the real reactant of the CO insertion is
   2.41 Angstrom long, against 2.27 to 2.30 with the other ligands).
2. **Better reference values.** Most real barriers belong to one conformer. The lowest conformers of the reactant and of the
   transition state, searched apart, are needed first: for some ligands their error is as large as that of the model.
3. **The real substituents at a cheaper level.** `E = E(model) + E_low(real) - E_low(model)`, with the model atoms at the high
   level and the real substituents at a low one, has the real shape, the conformers and the strain. It is
   made for a list of real ligands and has no continuous steric parameters. It also shows the best that any
   bodies could reach, and is the check of a recommendation.
4. **More than one body per substituent**, at the places of its groups in the real ligand (the three methyl groups
   of t-butyl, the ring of phenyl) instead of one on the axis. The places come from the structure and are not fitted, so
   that the count of fitted numbers stays the same.
5. **The strain of the ligand itself.** The bodies do not act on their own ligand, so that nothing opposes a change of its
   cone. A term for the R-P-R angles and the metal-P distance can be determined from the real ligand alone.
6. **Probes of the size of a real neighbour.** Single inert atoms fit between the groups of a substituent; methane,
   benzene or a second ligand do not. The distances should cover those that occur in crowded transition states.
   The parameters still come from probes and not from reactions.
7. **Sterics optimized apart from the electronic part.** In `optimize` the electronic slopes are the larger ones, and
   `level` and `potential` carry the bodies along through the correlations of the table. With these two held fixed, the remaining
   search shows what bulk alone does. It is worth doing only when the effect is larger than the error.
8. **Steric parameters for each conformer.** Search the conformers of the free ligand, and determine the numbers of the bodies for
   each of them from its own probes, with its energy above the lowest conformer. Every structure of a reaction
   then takes the conformer that is lowest there, so that a ligand can turn its groups away where it is crowded. No
   reaction is needed for the fit, as now. It takes one fit for each conformer, which is
   accepted. Conformers that exist only next to the metal are not found on the free ligand and are left out on purpose.

**What counts as an improvement.** Tested on ligands and reactions that were in no fit, and without PF3 and P(CF3)3: the share of
pairs in the right order has to rise clearly above the present 59 %, the spread of the barriers of the CO insertion has to come
near the real 13.5 kcal/mol (now 2.0), and no step may become clearly worse. A better fit to the probes alone is
not enough: the three shapes above differ there and not in the barriers.

## References

The coordinating atom that stays while its substituents become one-electron centres fitted to the lone
pair follows the frontier-orbital-consistent quantum capping potentials of Y. Ohnishi, Y. Nakao,
H. Sato, S. Sakaki, J. Phys. Chem. A 2008, 112, 1946 (doi:10.1021/jp710310s). The model atoms, the soft
bodies, and the fit are those of mopt-rs.
