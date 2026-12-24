# Descriptor catalogue (`mopt-descriptors`)

The crate `crates/mopt-descriptors` holds molecular descriptors written so that they can be
differentiated in the Cartesian coordinates: the geometry of rings and their neighbours, the
size of ligands and substituents, and the formulas of electronic descriptors on plain matrices;
and descriptors of the molecule as a whole: constitutional counts and sums, topological indices,
autocorrelations and BCUT of the molecular graph, the size and shape of the molecule, 3D-MoRSE
and RDF codes, and electronic ones from the charges, Fukui functions and orbital energies of a
calculation (charged partial surface areas, charge statistics, reactivity descriptors).
It depends on `libm` alone and builds for WebAssembly (`wasm32-unknown-unknown`); mopt-rs depends
on it, not the other way round.

The descriptors are used in three places:

- **Collective variables and objectives.** Every scalar geometric or steric descriptor is a
  function of the bias expressions of `-ubias` (and of `-uc`, the collective variables of
  `mdmain`, `run_biasopt`), with exact gradients and Hessians by automatic differentiation, so
  that `-bias_derivatives` and `run_biasopt` differentiate it like `dist` or `angle`
  ([Bias potentials](bias_potentials.md)). Of the descriptors of the molecule as a whole four
  are functions, on a group of atoms: `radius_of_gyration`, `npr1`, `npr2` and `asphericity`.
- **Output.** `run_descriptors -desc ...` writes them for a structure, on the rings,
  substituents, contacts and ligands of its bond graph or on given atoms, together with the
  electronic descriptors of [Electronic descriptors](descriptors.md).
- **Features.** The registry below states for each descriptor its inputs, unit, smoothness,
  derivatives, uses and source; `run_descriptors -desc list` prints it.

```bash
# Geometry and sterics of every ring and ligand, and the ring indices of the electrons:
run_descriptors complex.xyz -os gxtb -desc geometry sterics electronic
# Given inputs, parameters, and the gradients in the coordinates:
run_descriptors mol.xyz -os gxtb -desc homa cp_theta sterimol_l sterimol_b1 sterimol_b5 \
    -desc_on "bla:1-8" -desc_sterimol 3-7 -desc_param beta=200 -desc_gradients
# A bias on the planarity of a ring and on the cone angle of a phosphine (atomic units):
optmain mol.xyz -os gxtb -ubias "0.5 * 0.2 * (ring_planarity([1-6]))^2"
optmain complex.xyz -os gxtb -ubias "0.01 * (cone_angle(1, 2, [2-14]) - 160 * deg)^2"
```

## Conventions

- **Units.** The crate takes positions in Bohr and gives Bohr, radians, Bohr^2, percent or
  numbers (the bias expressions see these); the files of `run_descriptors` give both the value
  in the unit shown (Angstrom, degrees, Angstrom^2, Debye) and in atomic units.
- **Inputs.** A ring or a chain is a list of atoms in their order (`[1-6]`, `[1,2,6,5,4,3]`); an
  atom is one number; a set (a ligand, a substituent, the surroundings of a surface) is a list.
  In `run_descriptors` the rings are the smallest set of smallest rings of the bond graph (bonds
  within 1.2 times the sums of the covalent radii, the bonds to metals left out) unless
  `-desc_rings` gives them; `-desc_on NAME:ATOMS;ATOMS;...` puts any geometric or steric
  descriptor on given atoms.
- **The mean plane of a ring** is that of Cremer and Pople (a closed form): its normal `n` points
  to the side from which the ring atoms run clockwise. The faces of `face_area_up` and
  `face_area_down` are the sides `n` points to and away from.
- **Smooth versions.** A definition with a maximum, a minimum or a cutoff is not differentiable
  where the maximum changes hands. Each such descriptor uses a smooth version with a parameter
  (the log-sum-exp maximum `m + (1/beta) ln sum exp(beta (x_i - m))`, which lies between `max x_i`
  and `max x_i + ln(n)/beta`, or the logistic step of width `w`), and the tests check that it
  converges to the sharp definition as the parameter sharpens. The defaults are in the table;
  `-desc_param NAME=VALUE` (atomic units) changes them in `run_descriptors`; the functions of
  `-ubias` take the defaults.
- **Where a descriptor is not differentiable** the table says so (a planar ring for its root
  mean square height, the ideal chair for the puckering angle theta, zero offset for the slip of
  a stacked ring, ...). The exact derivatives exist everywhere else. At such a point the
  derivatives the descriptors give are finite (the derivative of one side, or zero across the
  kink), never infinite or not a number, and so are those of an expression of `-ubias` and its
  Hessian: the test `descriptor_derivatives` checks this at planar benzene, the ideal chair, a
  metal over the centre of a ring, the sandwich and T-shaped dimers, a C-H on the axis of a
  ring, methane and planar BH3, and the exact derivatives against central differences off them
  (2.4.1). A bias that is to take a structure off such a point exerts no force there along the
  kink; the noise of an optimized structure is enough to start it (`ring_planarity` from the
  planar minimum of benzene in a run with g-xTB).
- **Cost.** Most descriptors cost about as much as a few angles. Those on grids or surfaces
  do not: for a metal and a ligand of 15 atoms (test build, opt-level 1) `buried_volume` takes
  0.7 s for the gradient and 28 s with the exact Hessian, `solid_cone_angle` 0.015 s and 0.8 s,
  `face_area_up` of a benzene ring among 27 atoms 0.05 s and 4.4 s (the test
  `cost_of_the_grid_descriptors`); a coarser grid (`-desc_param buried_volume.spacing=...`)
  makes them cheaper in `run_descriptors`. All descriptors of a structure, `-desc all` on
  testosterone (49 atoms) with g-xTB, take 2.8 s in the test build against 0.5 s without
  `-desc` (993 values; the test `cost_of_desc_all`).
- **Derivatives.** Those of the geometric and steric descriptors are exact (automatic
  differentiation of the formula: gradients, Hessians and the mixed derivatives in the
  constants of a bias). Those of the electronic descriptors are central differences of whole
  calculations at steps of 0.005 Bohr (`-desc_gradients`); analytic derivatives of charges and
  bond orders through the response of the SCF are not implemented.

## Geometric descriptors

- **Ring geometry**: the centroid; the normal of the mean plane; the root mean square height of
  the atoms over it; the largest height (smooth maximum of the heights and their negatives);
  the normalized inertia defect `2 l1 / (l2 + l3)` of the gyration tensor (zero for a planar
  ring; its smallest eigenvalue from the closed form for a 3x3 matrix, refined by three Newton
  steps in the scalar of the derivatives, which makes the first and second derivatives exact).
- **HOMA** (Kruszewski and Krygowski 1972; heteroatom types: Krygowski 1993):
  `HOMA = 1 - (1/n) sum_j alpha_j (R_opt,j - R_j)^2` over the bonds of the ring, with the
  parameters of C-C (1.388 Angstrom, 257.7), C-N, C-O, C-P, C-S, N-N and N-O; its parts EN (the
  mean bond length of each type against `R_opt`) and GEO (the alternation within each type), with
  `HOMA = 1 - EN - GEO` (Krygowski and Cyranski 1996, per bond type for heterocycles).
- **Julg's index** (Julg and Francois 1967): `A = 1 - (225/n) sum_j (1 - R_j/R_mean)^2`, from the
  bond lengths alone (1 for equal bonds, 0 for the Kekule ring of 1.33 and 1.52 Angstrom).
- **Bird's index** I5/I6 (Bird 1985, 1986) from Gordy bond orders `N = a/R^2 - b`, with the
  reference `V_K` of the Kekule structure of bond orders 1 and 2 (35 for five members, 33.3 for
  six).
- **Bond length alternation**: the mean of the odd bonds less the mean of the even bonds of a
  chain (`bla`) or of a ring of an even number of members (`ring_bla`).
- **Cremer-Pople puckering** (Cremer and Pople 1975): the total amplitude `Q`, the angle `theta`
  of six-membered rings (0 or 180 degrees a chair, depending on the numbering; 90 degrees boats
  and twist boats) and the phase `phi_2`.
- **Substituents**: the torsion ortho-ipso-X-Y of a substituent X-Y, the ring angle at the ipso
  atom, the torsion of a biaryl about the bond between the rings, and the angle between two ring
  planes.
- **Contacts** (Janiak 2000 for pi stacking): the distance between ring centroids, the height of
  the second centroid over the first plane, the offset in that plane and the slip angle; CH-pi
  (H to the centroid, the height of H, the angle C-H...centroid); cation-pi (distance and angle
  to the normal); a metal over a ring (centroid distance, height, slip, mean and spread of the
  metal-ring atom distances).
- **POAV1** (Haddon 1986): the pyramidalization angle `theta_sigma_pi - 90 degrees` of a centre
  with three neighbours, from the axis that makes equal angles with the three bonds.
- **Faces of a pi plane**: the solvent-accessible area (Shrake and Rupley 1973) of the ring atoms
  on each side of the mean plane, among the atoms that bury them: points on spheres of radius
  van der Waals + 1.4 Angstrom in the frame of the ring, buried smoothly (logistic of width
  0.05 Angstrom) and split between the faces smoothly.

## Steric descriptors

The radii are those of Bondi (1964) where he gives one, else those of Alvarez (2013).

- **Cone angle** (Tolman 1977): the apex angle of the cone at the metal about the axis to the
  donor atom that holds the van der Waals spheres of the ligand; each atom needs the half-angle
  `alpha_i + asin(r_i/d_i)`, and the cone angle is twice their smooth maximum (`beta` = 500 per
  radian). For a ligand of three equal substituents this is Tolman's construction; his mean over
  the substituents of an unsymmetrical ligand and the exact cone angle with a free axis are other
  definitions.
- **Solid cone angle and G** (Immirzi and Musco 1977; Guzei and Wendt 2006): the solid angle
  `Omega` of the shadow of the ligand on a sphere around the metal, as the cone angle of the same
  solid angle and as the percentage `G = 100 Omega / 4 pi`; the edge of every shadow is smoothed
  in its cosine (width 0.005) and the sphere has 4000 directions.
- **Percent buried volume** (Hillier et al. 2003; Poater et al. 2009, SambVca): the percentage of
  a sphere of 3.5 Angstrom around the metal filled by the spheres of the ligand atoms (Bondi
  radii times 1.17), on a grid of 0.1 Angstrom with a smooth occupancy (width 0.05 Angstrom).
  The metal is the atom of the structure (SambVca places it at a fixed distance from the donor
  for a free ligand).
- **Sterimol** (Verloop 1976): for a substituent bonded through its atom B to the atom A of the
  rest, `L` along A->B from A, `B5` the largest and `B1` the smallest width perpendicular to the
  axis (360 directions), with smooth extrema (`beta` = 100 per Bohr). With Bondi radii the numbers
  differ from Verloop's tables, which used his own radii.

## Electronic descriptors

From the orbitals of a calculator (formulas on plain matrices in the crate, the calculation in
mopt-rs; see [Electronic descriptors](descriptors.md) for which calculators give what):
Mulliken and Loewdin charges and spin populations, Mayer and Wiberg bond orders, delocalization
indices of the Loewdin atoms (Fradera, Austen and Bader 1999, with the atomic overlap matrices
of the orthogonalized atomic orbitals; for a single determinant they equal the Wiberg indices of
that basis), Giambiagi's multicentre index I_ring of a ring in its order, the MCI of Bultinck,
Ponec and Van Damme (I_ring summed over the distinct cycles of the ring atoms, rings of up to ten
atoms), AV1245 of Matito (2016) and AVmin (Casademont-Reig et al. 2018): 1000 times the mean
and the smallest absolute value of the four-centre electron sharing indices of the atoms in the
positions 1, 2, 4, 5 along the ring, each the four-centre MCI divided by its three orders of the
atoms (the normalization of the code of Matito's group), for rings of six atoms or more, which
unlike the MCI of all atoms do not shrink with the size of the ring; the
para-delocalization index PDI of six-membered rings, the aromatic fluctuation index
FLU (Matito, Duran and Sola 2005; it needs the reference delocalization indices of the bond
types of the same method, `-flu_ref C-C=...`), the dipole and the traceless quadrupole
(Buckingham) about the centre of the core charges, the electrostatic potential at the nuclei,
and the descriptors of conceptual DFT.

The moments and the potential at the nuclei come from the density and one-electron integrals
over the Gaussian basis of the orbitals (McMurchie and Davidson's method in the crate) where the
calculator hands out its basis (the built-in g-xTB) and the integrals reproduce its overlap;
with a valence basis the core charges are the valence electrons of the neutral atoms, so the
potential at a nucleus is that of the valence density and the other cores. Without a basis the
moments are those of the Loewdin charges as point charges (the rows say so) and there is no
potential at the nuclei.

## Descriptors of the molecule as a whole

Each lag, order, weight or point of a vector descriptor counts as one descriptor (332 from the
structure, 198 electronic). `run_descriptors -desc CLASS` takes them by class:

- **`constitutional`** (the hydrogen-filled bond graph): atoms, atoms of H, B, C, N, O, F, Si,
  P, S, Cl, Br and I, heteroatoms, halogens, bonds and bonds by order, rings by size (3 to 11,
  12 or more), heteroaromatic rings, tetrahedral stereocentres (atoms whose neighbours all
  differ after a refinement of the graph), the monoisotopic mass, and the sums and means over
  the atoms of the van der Waals volume, Sanderson's electronegativity, the polarizability and
  the first ionization energy and the mean atomic mass. The heavy atoms, the molecular weight,
  the rings, the aromatic rings and the fraction of sp3 carbons are the existing counts of
  mopt-chem (the ones `moledit descriptors` shows), listed here and not counted as new.
- **`topological`** (the hydrogen-depleted graph, its largest part): Wiener index and mean
  distance, Balaban's J, Harary, the Zagreb indices, the connectivity indices of Randic and
  Kier-Hall (paths of 0 to 4 bonds, clusters of 3 and 4, path-cluster of 4) with degrees and
  with valence deltas, Kier's kappa and kappa-alpha of orders 1 to 3 and the flexibility, the
  topological radius and diameter, Petitjean's index, the eccentric connectivity, Schultz's
  MTI, Hosoya's Z, the Kirchhoff and Estrada indices, the simple paths of 1 to 10 bonds and all
  of them, the total walk count, and Basak's information contents IC, SIC, CIC and BIC of the
  neighbourhoods of orders 0 to 5 (the hydrogen-filled graph).
- **`autocorrelation`**: Moreau-Broto (lags 0 to 8), Moran and Geary (lags 1 to 8) over the
  topological distances of the hydrogen-filled graph, weighted by the atomic mass, the van der
  Waals volume, Sanderson's electronegativity and the polarizability.
- **`bcut`**: the highest and lowest eigenvalues of Burden's matrix of the hydrogen-depleted
  graph with those four weights on the diagonal.
- **`shape`** (all atoms; exact derivatives): the radius of gyration, the principal moments of
  inertia, the normalized ratios NPR1 and NPR2 (Sauer and Schwarz), the asphericity (0 for a
  sphere, 1/4 for a disc, 1 for a rod), the eccentricity, spherocity and inertial shape factor,
  the gravitational indices of all pairs and of the bonds (Katritzky et al.), and the geometric
  radius, diameter and shape coefficient (Petitjean; smooth extrema).
- **`morse`**, **`rdf`** (all atoms; exact derivatives): the 3D-MoRSE code at `s = 0..31`
  per Angstrom, unweighted and weighted by the masses, and the RDF code at `R = 1.0..15.5`
  Angstrom (smoothing `B`, default 100 per Angstrom^2, `-desc_param rdf.b=...` in per Bohr^2).
- **`electronic-autocorrelation`**, **`electronic-bcut`**: the same with the Mulliken and
  Loewdin charges and the condensed Fukui functions f+ and f- (the charges of the hydrogens
  added to their heavy atoms for BCUT).
- **`electronic-morse`**: the 3D-MoRSE code of the Loewdin charges.
- **`cpsa`**: the 25 charged partial surface areas of Stanton and Jurs (PPSA, PNSA, DPSA, FPSA,
  FNSA, WPSA, WNSA of orders 1 to 3, RPCG, RNCG, RPCS, RNCS) of the Loewdin charges, with the
  solvent-accessible areas of the atoms (Shrake and Rupley, 1000 points per atom, a probe of
  1.4 Angstrom, the radii of the steric descriptors) in Angstrom^2. The points lie in the frame of
  the principal axes of the atoms (2.4.1), so that a turned molecule has the same areas; the
  counted points still make the areas differ from exact ones by about a per cent (more for a
  small sum such as the PNSA of mostly buried atoms), and axes of equal moments (a symmetric or
  spherical top) leave a turn about them free.
- **`charge-statistics`**: the largest and smallest charge, the sums of the positive, negative
  and absolute charges, the mean absolute charge and the polarity `q_max - q_min`, Mulliken and
  Loewdin.
- **`reactivity`**: Koopmans' ionization potential, electron affinity, hardness, chemical
  potential and electrophilicity from the orbital energies; the orbitals HOMO-1, HOMO-2,
  LUMO+1, LUMO+2; from the vertical energies of the ions the softness, the largest charge
  uptake, the electron-donating and -accepting powers, the electrofugality and nucleofugality,
  and per atom the local softnesses and philicities of f+ and f-.

The weights come from primary compilations: the standard atomic weights of CIAAW (2021, Zr of
2024), the masses of AME2020, the first ionization energies of the NIST Atomic Spectra
Database, the polarizabilities of Schwerdtfeger and Nagle, the van der Waals volumes of the
radii of Bondi (and of Mantina et al. where Bondi gives none), and Sanderson's electronegativities
(from a data handbook; not checked against Sanderson's papers). An element a table does not
hold (Sanderson's electronegativity of a transition metal, for example) leaves the descriptors
that need it out, with the reason. Values that a structure does not define (Moran's coefficient
at a lag without pairs, kappa 3 without paths of three bonds) are left out with a note in
`descriptors_extended.json`.

The descriptors of the graph are functions of the bond graph: piecewise constant in the
coordinates, without derivatives. Those of the charges and orbital energies of `N` have
central-difference gradients like the other electronic ones; those of the ions (Fukui
functions, vertical energies) and the charged partial surface areas (the point method is
piecewise constant) have none.

```bash
run_descriptors mol.xyz -os gfnff -desc constitutional topological autocorrelation bcut shape
run_descriptors mol.xyz -os gxtb -desc cpsa reactivity electronic-autocorrelation -desc_gradients
optmain mol.xyz -os gxtb -ubias "0.05 * (npr1([1-20]) - 0.3)^2"
```

## Files of `run_descriptors -desc`

- `descriptors_extended.csv`: `name,atoms,component,value,unit,value_au,unit_au,method` (atoms
  from 1, a space between the atoms of an input and `;` between inputs; `method` is `AD` for the
  geometric ones, `density` or `Loewdin point charges` for the electronic ones, `graph` for
  those of the bond graph, `charges`, `orbitals`, `ions` or `charges, areas` for the
  electronic ones of the molecule as a whole; their atoms are empty).
- `descriptors_extended.json`: the same rows, the parameters given, and what was not computed
  with the reason.
- `descriptors_gradients.csv` (`-desc_gradients`): `name,atoms,component,atom,dx,dy,dz,method`
  in atomic units per Bohr.

## Validation

The tests (crate `mopt-descriptors`, `analysis::geometric_descriptors`,
`workflow::descriptors_extended`, `pes::bias::expression`) check:

- known values: benzene with C-C bonds of 1.388 Angstrom has HOMA = 1 and I6 = 100, at 1.397
  Angstrom HOMA = 1 - 257.7 x 0.009^2; a Kekule ring of 1.467/1.349 Angstrom has HOMA = 0 (EN and
  GEO as by hand); Julg's index is 1 for equal bonds and 0 for the Kekule ring of 1.33/1.52
  Angstrom; the chair of cyclohexane has theta = 0 or 180 degrees and a boat 90 degrees;
  a tetrahedral centre has a POAV1 pyramidalization of 19.47 degrees; one sphere has the cone
  angle `2 asin(r/d)` and the solid angle `2 pi (1 - cos beta)`; a sphere around the metal
  fills `(r/R)^3` of the buried volume; Sterimol L, B1 and B5 of a symmetric substituent by hand;
  Hueckel benzene has delocalization indices 4/9, 0 and 1/9 (ortho, meta, para), PDI = 1/9, a
  six-centre index of 64/729, and AV1245 equal to 1000/3 times the MCI of the atoms 1, 2, 4,
  5;
- known values of the descriptors of the molecule: the Wiener indices of the alkanes (n-butane
  10, isobutane 9, the octanes n-octane 84, 2,2,4-trimethylpentane 66, 2,2,3,3-tetramethylbutane
  58), Randic's connectivity of those octanes (3.914, 3.417, 3.250), Balaban's J of n-butane
  (1.975), isobutane (2.324) and a six-ring (2), Kier's kappa of n-pentane (5, 4, 4) and
  neopentane, Hosoya's Z of the chains (Fibonacci numbers) and of a six-ring (18), the information
  content of methane; identities: `W(P_n) = n (n^2 - 1)/6`, Kirchhoff equal to Wiener on trees and
  `(n^3 - n)/12` on a cycle, M1 the sum of the squared degrees, the autocorrelation of lag 0 the
  sum of the squared weights, NPR1 + NPR2 >= 1 with a rod at (0, 1), a disc at (1/2, 1/2) and a
  sphere at (1, 1); every descriptor of the graph the same under a renumbering of the atoms,
  every descriptor of the shape and the radial codes under renumbering, translations and
  rotations;
- invariance of every geometric descriptor under translations and rotations;
- the gradients (and in mopt-rs the Hessians) of every geometric and steric descriptor by
  automatic differentiation against central differences;
- the smooth versions against the sharp definitions as the parameters sharpen;
- the integrals over Gaussian functions against closed forms and against the overlap of the
  orbitals of g-xTB; the electronic formulas against PySCF (below).

<!-- validation numbers: begin -->
**Against PySCF** (`tools/golden/descriptors_pyscf.py`, the test `descriptors_pyscf`). With
PySCF's basis and densities (water HF/def2-TZVP with f functions, formaldehyde HF/def2-SVP, the
amidogen radical UHF/def2-SVP) the integrals and formulas of the crate give PySCF's numbers: the
largest differences are 1e-13 for the Mulliken and Loewdin charges and spin populations, 7e-14
for the Mayer bond orders and delocalization indices, 7e-15 for the dipole, 2e-14 for the
quadrupole and 6e-14 for the potential at the nuclei (atomic units), the overlap agreeing to
within 1e-9. Over nine molecules (water, ammonia, formaldehyde, methanol, hydrogen fluoride,
acetonitrile, ethylene, benzene, pyridine) the values of the built-in g-xTB rank like those of
HF/def2-SVP (Spearman correlation): Loewdin charges 0.885 (54 atoms), delocalization indices
0.949 (94 pairs), dipoles 0.950. The ring indices of g-xTB and HF/def2-SVP:

| ring | I_ring | MCI | PDI | AV1245 |
|---|---|---|---|---|
| benzene, g-xTB | 0.0886 | 0.1323 | 0.1178 | 16.6 |
| benzene, HF/def2-SVP | 0.0681 | 0.1017 | 0.1127 | 13.8 |
| pyridine, g-xTB | 0.0871 | 0.1299 | 0.1169 | 16.1 |
| pyridine, HF/def2-SVP | 0.0685 | 0.1025 | 0.1127 | 13.5 |
<!-- validation numbers: end -->

## The registry

`run_descriptors -desc list` prints this table; a test keeps this page equal to the registry of
the crate.

<!-- registry table: begin -->
| name | class | inputs | unit | differentiable | derivatives | uses | parameters | what | source |
|---|---|---|---|---|---|---|---|---|---|
| `ring_centroid` | ring | ring | angstrom (x, y, z) | smooth | AD | feature | - | centroid of the ring atoms | D. Cremer, J. A. Pople, J. Am. Chem. Soc. 1975, 97, 1354 (10.1021/ja00839a011) |
| `ring_normal` | ring | ring |  (x, y, z) | smooth | AD | feature | - | unit normal of the mean plane (the atoms run clockwise seen from its side) | D. Cremer, J. A. Pople, J. Am. Chem. Soc. 1975, 97, 1354 (10.1021/ja00839a011) |
| `ring_planarity` | ring | ring | angstrom | not at a planar ring (value 0) | AD | CV, objective, feature | - | root mean square height of the ring atoms over the mean plane | D. Cremer, J. A. Pople, J. Am. Chem. Soc. 1975, 97, 1354 (10.1021/ja00839a011) |
| `ring_max_deviation` | ring | ring | angstrom | smooth | AD | CV, objective, feature | beta=100 | largest height of a ring atom over the mean plane (smooth maximum) | D. Cremer, J. A. Pople, J. Am. Chem. Soc. 1975, 97, 1354 (10.1021/ja00839a011) |
| `ring_inertia_planarity` | ring | ring | - | not where the smallest eigenvalue of the gyration tensor is degenerate | AD | CV, objective, feature | - | normalized inertia defect 2 l1/(l2 + l3) of the gyration tensor (0: planar) | O. K. Smith, Commun. ACM 1961, 4, 168 (10.1145/355578.366316), the eigenvalues |
| `homa` | aromaticity | ring | - | smooth | AD | CV, objective, feature | - | harmonic oscillator model of aromaticity, with heteroatom bond types | J. Kruszewski, T. M. Krygowski, Tetrahedron Lett. 1972, 13, 3839 (10.1016/S0040-4039(01)94175-9); T. M. Krygowski, J. Chem. Inf. Comput. Sci. 1993, 33, 70 (10.1021/ci00011a011) |
| `homa_en` | aromaticity | ring | - | smooth | AD | CV, objective, feature | - | EN part of HOMA (mean bond lengths against R_opt, per bond type) | T. M. Krygowski, M. Cyranski, Tetrahedron 1996, 52, 1713 (10.1016/0040-4020(95)01007-6) |
| `homa_geo` | aromaticity | ring | - | smooth | AD | CV, objective, feature | - | GEO part of HOMA (alternation of the bond lengths, per bond type) | T. M. Krygowski, M. Cyranski, Tetrahedron 1996, 52, 1713 (10.1016/0040-4020(95)01007-6) |
| `bird_index` | aromaticity | ring | - | not where all Gordy bond orders are equal (value 100) | AD | CV, objective, feature | - | Bird's index I5 (five members) or I6 (six) from Gordy bond orders | C. W. Bird, Tetrahedron 1985, 41, 1409 (10.1016/S0040-4020(01)96543-3); Tetrahedron 1986, 42, 89 (10.1016/S0040-4020(01)87405-6) |
| `julg_index` | aromaticity | ring | - | smooth | AD | CV, objective, feature | - | Julg's index 1 - (225/n) sum (1 - R_j/R_mean)^2 (0 for the Kekule ring of 1.33/1.52 angstrom) | A. Julg, P. Francois, Theor. Chim. Acta 1967, 8, 249 (10.1007/BF00527311) |
| `bla` | aromaticity | path | angstrom | smooth | AD | CV, objective, feature | - | bond length alternation along a chain: mean of bonds 1,3,.. less mean of bonds 2,4,.. | bond lengths |
| `ring_bla` | aromaticity | ring | angstrom | smooth | AD | CV, objective, feature | - | bond length alternation around a ring of an even number of members | bond lengths |
| `cp_amplitude` | puckering | ring | angstrom | not at a planar ring (Q = 0) | AD | CV, objective, feature | - | total puckering amplitude Q of Cremer and Pople | D. Cremer, J. A. Pople, J. Am. Chem. Soc. 1975, 97, 1354 (10.1021/ja00839a011) |
| `cp_theta` | puckering | ring | deg | not at Q = 0 nor at an ideal chair (theta 0 or 180) | AD | CV, objective, feature | - | puckering angle theta of a six-membered ring (0/180 chair, 90 boat/twist) | D. Cremer, J. A. Pople, J. Am. Chem. Soc. 1975, 97, 1354 (10.1021/ja00839a011) |
| `cp_phi` | puckering | ring | deg | not where q2 = 0; periodic (2 pi) | AD | CV, objective, feature | - | puckering phase phi_2 (rings of five or more members), in [0, 360) | D. Cremer, J. A. Pople, J. Am. Chem. Soc. 1975, 97, 1354 (10.1021/ja00839a011) |
| `substituent_torsion` | substituent | ring, atom, atom | deg | not where three of the four atoms are collinear | AD | CV, objective, feature | - | torsion ortho-ipso-X-Y of a substituent X-Y (ipso: the ring atom nearest X; ortho: the ring atom before it) | IUPAC torsion angle |
| `ipso_angle` | substituent | ring, atom | deg | smooth | AD | CV, objective, feature | - | ring angle at the ipso atom (the ring atom nearest the substituent atom X) | bond angle |
| `biaryl_torsion` | substituent | ring, ring | deg | not where three of the four atoms are collinear | AD | CV, objective, feature | - | torsion A1-A0-B0-B1 about the bond of two rings (A0, B0: the nearest pair; A1, B1: the ring atoms before them) | IUPAC torsion angle |
| `ring_plane_angle` | stacking | ring, ring | deg | not at 0 and 90 degrees | AD | CV, objective, feature | - | angle between the mean planes of two rings, in [0, 90] | C. Janiak, J. Chem. Soc., Dalton Trans. 2000, 3885 (10.1039/B003010O) |
| `stack_distance` | stacking | ring, ring | angstrom | smooth | AD | CV, objective, feature | - | distance between the centroids of two rings | C. Janiak, J. Chem. Soc., Dalton Trans. 2000, 3885 (10.1039/B003010O) |
| `stack_height` | stacking | ring, ring | angstrom | not where the second centroid lies in the first plane | AD | CV, objective, feature | - | interplanar distance: height of the second centroid over the plane of the first ring | C. Janiak, J. Chem. Soc., Dalton Trans. 2000, 3885 (10.1039/B003010O) |
| `stack_offset` | stacking | ring, ring | angstrom | not at zero offset | AD | CV, objective, feature | - | horizontal displacement of the second centroid in the plane of the first ring | C. Janiak, J. Chem. Soc., Dalton Trans. 2000, 3885 (10.1039/B003010O) |
| `stack_slip_angle` | stacking | ring, ring | deg | not at zero offset nor in the plane | AD | CV, objective, feature | - | angle between the centroid-centroid vector and the normal of the first ring | C. Janiak, J. Chem. Soc., Dalton Trans. 2000, 3885 (10.1039/B003010O) |
| `ch_pi_distance` | contact | ring, atom, atom | angstrom | smooth | AD | CV, objective, feature | - | CH-pi: distance from H (third input; C second) to the ring centroid | M. Nishio, CrystEngComm 2004, 6, 130 (10.1039/B313104A) |
| `ch_pi_height` | contact | ring, atom, atom | angstrom | not where H lies in the plane | AD | CV, objective, feature | - | CH-pi: height of H over the ring plane | M. Nishio, CrystEngComm 2004, 6, 130 (10.1039/B313104A) |
| `ch_pi_angle` | contact | ring, atom, atom | deg | not at 180 degrees | AD | CV, objective, feature | - | CH-pi: angle C-H...centroid at H | M. Nishio, CrystEngComm 2004, 6, 130 (10.1039/B313104A) |
| `cation_pi_distance` | contact | ring, point | angstrom | smooth | AD | CV, objective, feature | - | cation-pi: distance from the ion (an atom or a centroid) to the ring centroid | J. C. Ma, D. A. Dougherty, Chem. Rev. 1997, 97, 1303 (10.1021/cr9603744) |
| `cation_pi_angle` | contact | ring, point | deg | not on the normal (0) nor in the plane | AD | CV, objective, feature | - | cation-pi: angle between centroid->ion and the ring normal, in [0, 90] | J. C. Ma, D. A. Dougherty, Chem. Rev. 1997, 97, 1303 (10.1021/cr9603744) |
| `metal_ring_distance` | metal-ring | ring, atom | angstrom | smooth | AD | CV, objective, feature | - | distance from the metal to the ring centroid | geometry of pi complexes |
| `metal_ring_height` | metal-ring | ring, atom | angstrom | not where the metal lies in the plane | AD | CV, objective, feature | - | distance from the metal to the mean plane of the ring | geometry of pi complexes |
| `metal_ring_slip` | metal-ring | ring, atom | angstrom | not at zero slip | AD | CV, objective, feature | - | slip: distance from the centroid to the projection of the metal on the plane | geometry of pi complexes |
| `metal_ring_mean` | metal-ring | ring, atom | angstrom | smooth | AD | CV, objective, feature | - | mean distance from the metal to the ring atoms | geometry of pi complexes |
| `metal_ring_spread` | metal-ring | ring, atom | angstrom | not at zero spread | AD | CV, objective, feature | - | standard deviation of the metal-ring atom distances | geometry of pi complexes |
| `poav` | pyramidalization | atom, atoms | deg | not at a planar centre (value 0) | AD | CV, objective, feature | - | POAV1 pyramidalization angle of a centre with three neighbours (second input) | R. C. Haddon, J. Am. Chem. Soc. 1986, 108, 2837 (10.1021/ja00271a009) |
| `face_area_up` | surface | ring, atoms | angstrom^2 | smooth | AD | CV, objective, feature | probe=2.645617, width=0.094486, face_width=0.094486, points=400 | solvent-accessible area of the ring atoms on the side of the normal (second input: the atoms that bury them) | A. Shrake, J. A. Rupley, J. Mol. Biol. 1973, 79, 351 (10.1016/0022-2836(73)90011-9) |
| `face_area_down` | surface | ring, atoms | angstrom^2 | smooth | AD | CV, objective, feature | probe=2.645617, width=0.094486, face_width=0.094486, points=400 | solvent-accessible area of the ring atoms on the other side | A. Shrake, J. A. Rupley, J. Mol. Biol. 1973, 79, 351 (10.1016/0022-2836(73)90011-9) |
| `cone_angle` | sterics | atom, atom, atoms | deg | smooth | AD | CV, objective, feature | beta=500 | cone angle at the metal (first input) about the axis to the donor (second) holding the ligand atoms (third), smooth maximum | C. A. Tolman, Chem. Rev. 1977, 77, 313 (10.1021/cr60307a002) |
| `solid_cone_angle` | sterics | atom, atoms | deg | smooth | AD | CV, objective, feature | width=0.005, points=4000 | cone angle of the solid angle of the shadow of the ligand (smooth edges) | I. A. Guzei, M. Wendt, Dalton Trans. 2006, 3991 (10.1039/B605102B) |
| `shielding_g` | sterics | atom, atoms | % | smooth | AD | CV, objective, feature | width=0.005, points=4000 | G parameter: percentage of the sphere around the metal shielded by the ligand | I. A. Guzei, M. Wendt, Dalton Trans. 2006, 3991 (10.1039/B605102B) |
| `buried_volume` | sterics | atom, atoms | % | smooth | AD | CV, objective, feature | sphere=6.614041, spacing=0.188973, width=0.094486, scale=1.17 | percent buried volume of the sphere around the metal (smooth occupancy) | A. Poater et al., Eur. J. Inorg. Chem. 2009, 1759 (10.1002/ejic.200801160) |
| `sterimol_l` | sterics | atom, atom, atoms | angstrom | smooth | AD | CV, objective, feature | beta=100, directions=360 | Sterimol L of the substituent (third input) bonded through its atom B (second) to the atom A (first) | A. Verloop, W. Hoogenstraaten, J. Tipker, in Drug Design, vol. VII (Academic Press, 1976), 165 (10.1016/B978-0-12-060307-7.50010-9) |
| `sterimol_b1` | sterics | atom, atom, atoms | angstrom | smooth except where an atom other than B lies on the axis | AD | CV, objective, feature | beta=100, directions=360 | Sterimol B1 (smallest width) | A. Verloop, W. Hoogenstraaten, J. Tipker, in Drug Design, vol. VII (Academic Press, 1976), 165 (10.1016/B978-0-12-060307-7.50010-9) |
| `sterimol_b5` | sterics | atom, atom, atoms | angstrom | smooth except where an atom other than B lies on the axis | AD | CV, objective, feature | beta=100, directions=360 | Sterimol B5 (largest width) | A. Verloop, W. Hoogenstraaten, J. Tipker, in Drug Design, vol. VII (Academic Press, 1976), 165 (10.1016/B978-0-12-060307-7.50010-9) |
| `mulliken_charge` | charges | atom | e | smooth where the electronic state does not change character | finite differences | feature | - | Mulliken charge | R. S. Mulliken, J. Chem. Phys. 1955, 23, 1833 (10.1063/1.1740588) |
| `loewdin_charge` | charges | atom | e | smooth where the electronic state does not change character | finite differences | feature | - | Loewdin charge | P.-O. Loewdin, J. Chem. Phys. 1950, 18, 365 (10.1063/1.1747632) |
| `mulliken_spin` | charges | atom | e | smooth where the electronic state does not change character | finite differences | feature | - | Mulliken spin population (alpha - beta) | R. S. Mulliken, J. Chem. Phys. 1955, 23, 1833 (10.1063/1.1740588) |
| `loewdin_spin` | charges | atom | e | smooth where the electronic state does not change character | finite differences | feature | - | Loewdin spin population (alpha - beta) | P.-O. Loewdin, J. Chem. Phys. 1950, 18, 365 (10.1063/1.1747632) |
| `mayer_bond_order` | bond orders | atom, atom | - | smooth where the electronic state does not change character | finite differences | feature | - | Mayer bond order | I. Mayer, Chem. Phys. Lett. 1983, 97, 270 (10.1016/0009-2614(83)80005-0) |
| `wiberg_bond_order` | bond orders | atom, atom | - | smooth where the electronic state does not change character | finite differences | feature | - | Wiberg bond order in the Loewdin basis | K. B. Wiberg, Tetrahedron 1968, 24, 1083 (10.1016/0040-4020(68)88057-3) |
| `delocalization_index` | bond orders | atom, atom | - | smooth where the electronic state does not change character | finite differences | feature | - | delocalization index from the atomic overlap matrices of Loewdin atoms | X. Fradera, M. A. Austen, R. F. W. Bader, J. Phys. Chem. A 1999, 103, 304 (10.1021/jp983362q); Loewdin atoms |
| `ring_index` | ring (electronic) | ring | - | smooth where the electronic state does not change character | finite differences | feature | - | Giambiagi multicentre index I_ring of the ring in its order | M. Giambiagi, M. S. de Giambiagi, C. D. dos Santos Silva, A. P. de Figueiredo, Phys. Chem. Chem. Phys. 2000, 2, 3381 (10.1039/B002009P) |
| `mci` | ring (electronic) | ring | - | smooth where the electronic state does not change character | finite differences | feature | - | multicentre index: I_ring summed over all orders of the ring atoms | P. Bultinck, R. Ponec, S. Van Damme, J. Phys. Org. Chem. 2005, 18, 706 (10.1002/poc.922) |
| `pdi` | ring (electronic) | ring | - | smooth where the electronic state does not change character | finite differences | feature | - | para-delocalization index of a six-membered ring | J. Poater, X. Fradera, M. Duran, M. Sola, Chem. Eur. J. 2003, 9, 400 (10.1002/chem.200390041) |
| `flu` | ring (electronic) | ring | - | smooth where the electronic state does not change character | finite differences | feature | - | aromatic fluctuation index (needs reference delocalization indices) | E. Matito, M. Duran, M. Sola, J. Chem. Phys. 2005, 122, 014109 (10.1063/1.1824895) |
| `av1245` | ring (electronic) | ring | - | smooth where the electronic state does not change character | finite differences | feature | - | AV1245: 1000 times the mean of the four-centre MCI / 3 of the atoms 1, 2, 4, 5 along the ring (rings of six or more) | E. Matito, Phys. Chem. Chem. Phys. 2016, 18, 11839 (10.1039/C6CP00636A) |
| `avmin` | ring (electronic) | ring | - | smooth where the electronic state does not change character | finite differences | feature | - | AVmin: 1000 times the smallest absolute four-centre MCI / 3 of the atoms 1, 2, 4, 5 along the ring (rings of six or more) | I. Casademont-Reig, T. Woller, J. Contreras-Garcia, M. Alonso, M. Torrent-Sucarrat, E. Matito, Phys. Chem. Chem. Phys. 2018, 20, 2787 (10.1039/C7CP07581B) |
| `dipole` | moments | molecule | debye (x, y, z, total) | smooth where the electronic state does not change character | finite differences | feature | - | dipole moment (about the centre of nuclear charge where it matters) | the density and the dipole integrals, or point charges |
| `quadrupole` | moments | molecule | debye angstrom (xx, yy, zz, xy, xz, yz) | smooth where the electronic state does not change character | finite differences | feature | - | traceless quadrupole moment (Buckingham) about the centre of nuclear charge | A. D. Buckingham, Q. Rev. Chem. Soc. 1959, 13, 183 (10.1039/QR9591300183) |
| `esp_nucleus` | moments | atom | hartree/e | smooth where the electronic state does not change character | finite differences | feature | - | electrostatic potential at the nucleus (without its own charge) | P. Politzer, R. G. Parr, J. Chem. Phys. 1974, 61, 4258 (10.1063/1.1681726) |
| `homo` | conceptual DFT | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | highest occupied orbital energy | the orbitals |
| `lumo` | conceptual DFT | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | lowest unoccupied orbital energy | the orbitals |
| `hardness` | conceptual DFT | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | hardness IP - EA (vertical, N+1 and N-1 single points) | R. G. Parr, W. Yang, Density-Functional Theory of Atoms and Molecules (1989) |
| `chemical_potential` | conceptual DFT | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | chemical potential -(IP + EA)/2 | R. G. Parr, W. Yang, Density-Functional Theory of Atoms and Molecules (1989) |
| `electrophilicity` | conceptual DFT | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | electrophilicity mu^2/(2 eta) | R. G. Parr, L. v. Szentpaly, S. Liu, J. Am. Chem. Soc. 1999, 121, 1922 (10.1021/ja983494x) |
| `fukui_plus` | conceptual DFT | atom | e | smooth where the electronic state does not change character | finite differences | feature | - | condensed Fukui function f+ (Mulliken populations) | W. Yang, W. J. Mortier, J. Am. Chem. Soc. 1986, 108, 5708 (10.1021/ja00279a008) |
| `fukui_minus` | conceptual DFT | atom | e | smooth where the electronic state does not change character | finite differences | feature | - | condensed Fukui function f- | W. Yang, W. J. Mortier, J. Am. Chem. Soc. 1986, 108, 5708 (10.1021/ja00279a008) |
| `dual_descriptor` | conceptual DFT | atom | e | smooth where the electronic state does not change character | finite differences | feature | - | dual descriptor f+ - f- | C. Morell, A. Grand, A. Toro-Labbe, J. Phys. Chem. A 2005, 109, 205 (10.1021/jp046577a) |
| `atom_count` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | atoms, hydrogens included | counts of the bond graph |
| `element_counts` | constitutional | molecule |  (H, B, C, N, O, F, Si, P, S, Cl, Br, I) | piecewise constant (bond graph) | none (bond graph) | feature | - | atoms of H, B, C, N, O, F, Si, P, S, Cl, Br, I | counts of the bond graph |
| `heteroatom_count` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | atoms other than C and H | counts of the bond graph |
| `halogen_count` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | atoms of F, Cl, Br, I, At | counts of the bond graph |
| `bond_count` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | bonds of the hydrogen-filled graph | counts of the bond graph |
| `bond_order_counts` | constitutional | molecule |  (single, double, triple, aromatic) | piecewise constant (bond graph) | none (bond graph) | feature | - | single (bonds to H included), double, triple and aromatic bonds | counts of the bond graph |
| `ring_size_counts` | constitutional | molecule |  (3, 4, 5, 6, 7, 8, 9, 10, 11, 12+) | piecewise constant (bond graph) | none (bond graph) | feature | - | rings of the smallest set of smallest rings by size | counts of the bond graph |
| `heteroaromatic_ring_count` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | rings with all bonds aromatic and an atom other than C | counts of the bond graph |
| `stereocentre_count` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | tetrahedral centres with all neighbours different (refinement of the graph) | B. Weisfeiler, A. Leman 1968; H. L. Morgan, J. Chem. Doc. 1965, 5, 107 (10.1021/c160017a018), the classes |
| `monoisotopic_mass` | constitutional | molecule | u | piecewise constant (bond graph) | none (bond graph) | feature | - | mass of the molecule of the most abundant isotopes | properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. (10.1021/jp8111556) radii |
| `mean_atomic_mass` | constitutional | molecule | u | piecewise constant (bond graph) | none (bond graph) | feature | - | mean standard atomic weight of the atoms | properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. (10.1021/jp8111556) radii |
| `sum_vdw_volume` | constitutional | molecule | angstrom^3 | piecewise constant (bond graph) | none (bond graph) | feature | - | sum of the van der Waals volumes 4/3 pi r^3 of the atoms | properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. (10.1021/jp8111556) radii |
| `mean_vdw_volume` | constitutional | molecule | angstrom^3 | piecewise constant (bond graph) | none (bond graph) | feature | - | mean van der Waals volume of the atoms | properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. (10.1021/jp8111556) radii |
| `sum_electronegativity` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | sum of the Sanderson electronegativities of the atoms | properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. (10.1021/jp8111556) radii |
| `mean_electronegativity` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | mean Sanderson electronegativity of the atoms | properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. (10.1021/jp8111556) radii |
| `sum_polarizability` | constitutional | molecule | angstrom^3 | piecewise constant (bond graph) | none (bond graph) | feature | - | sum of the static polarizabilities of the atoms | properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. (10.1021/jp8111556) radii |
| `mean_polarizability` | constitutional | molecule | angstrom^3 | piecewise constant (bond graph) | none (bond graph) | feature | - | mean static polarizability of the atoms | properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. (10.1021/jp8111556) radii |
| `sum_ionization_energy` | constitutional | molecule | ev | piecewise constant (bond graph) | none (bond graph) | feature | - | sum of the first ionization energies of the atoms | properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. (10.1021/jp8111556) radii |
| `mean_ionization_energy` | constitutional | molecule | ev | piecewise constant (bond graph) | none (bond graph) | feature | - | mean first ionization energy of the atoms | properties: CIAAW 2021 (10.1515/pac-2019-0603); AME2020 (10.1088/1674-1137/abddaf); NIST ASD 5.12 (10.18434/T4W30F); Schwerdtfeger-Nagle (10.1080/00268976.2018.1535143); Sanderson 1983 (10.1021/ja00346a026); Bondi (10.1021/j100785a001) and Mantina et al. (10.1021/jp8111556) radii |
| `heavy_atom_count` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | atoms other than H (the existing count of mopt-chem) | the counts of mopt-chem (mopt_chem::descriptors) |
| `molecular_weight` | constitutional | molecule | u | piecewise constant (bond graph) | none (bond graph) | feature | - | molecular weight (the existing value of mopt-chem) | the counts of mopt-chem (mopt_chem::descriptors) |
| `ring_count` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | rings of the smallest set of smallest rings (the existing count of mopt-chem) | the counts of mopt-chem (mopt_chem::descriptors) |
| `aromatic_ring_count` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | aromatic rings (the existing count of mopt-chem) | the counts of mopt-chem (mopt_chem::descriptors) |
| `fraction_sp3` | constitutional | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | fraction of the carbons that are sp3 (the existing value of mopt-chem) | F. Lovering, J. Bikker, C. Humblet, J. Med. Chem. 2009, 52, 6752 (10.1021/jm901241e) |
| `wiener` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | Wiener index: sum of the topological distances | H. Wiener, J. Am. Chem. Soc. 1947, 69, 17 (10.1021/ja01193a005) |
| `wiener_mean` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | mean topological distance | H. Wiener, J. Am. Chem. Soc. 1947, 69, 17 (10.1021/ja01193a005) |
| `balaban_j` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | Balaban's distance connectivity J | A. T. Balaban, Chem. Phys. Lett. 1982, 89, 399 (10.1016/0009-2614(82)80009-2) |
| `harary` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | Harary index: sum of the reciprocal distances | D. Plavsic, S. Nikolic, N. Trinajstic, Z. Mihalic, J. Math. Chem. 1993, 12, 235 (10.1007/BF01164638) |
| `zagreb_m1` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | first Zagreb index: sum of the squared degrees | I. Gutman, N. Trinajstic, Chem. Phys. Lett. 1972, 17, 535 (10.1016/0009-2614(72)85099-1) |
| `zagreb_m2` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | second Zagreb index: sum over bonds of the products of degrees | I. Gutman, B. Ruscic, N. Trinajstic, C. F. Wilcox, J. Chem. Phys. 1975, 62, 3399 (10.1063/1.430994) |
| `chi` | topological | molecule |  (0, 1, 2, 3p, 4p, 3c, 4c, 4pc) | piecewise constant (bond graph) | none (bond graph) | feature | - | connectivity indices: paths of 0-4 bonds, clusters of 3 and 4, path-cluster of 4 | M. Randic, J. Am. Chem. Soc. 1975, 97, 6609 (10.1021/ja00856a001); L. B. Kier, L. H. Hall, W. J. Murray, M. Randic, J. Pharm. Sci. 1975, 64, 1971 (10.1002/jps.2600641214) |
| `chi_valence` | topological | molecule |  (0, 1, 2, 3p, 4p, 3c, 4c, 4pc) | piecewise constant (bond graph) | none (bond graph) | feature | - | valence connectivity indices (Kier-Hall delta_v; main-group elements) | L. B. Kier, L. H. Hall, J. Pharm. Sci. 1981, 70, 583 (10.1002/jps.2600700602); 1983, 72, 1170 (10.1002/jps.2600721016) |
| `kappa` | topological | molecule |  (1, 2, 3) | piecewise constant (bond graph) | none (bond graph) | feature | - | Kier's shape indices of orders 1-3 | L. B. Kier, Quant. Struct.-Act. Relat. 1985, 4, 109 (10.1002/qsar.19850040303); 1986, 5, 1 (10.1002/qsar.19860050102) |
| `kappa_alpha` | topological | molecule |  (1, 2, 3) | piecewise constant (bond graph) | none (bond graph) | feature | - | Kier's kappa-alpha indices (covalent radii by hybridization) | L. B. Kier, Quant. Struct.-Act. Relat. 1986, 5, 7 (10.1002/qsar.19860050103); L. H. Hall, L. B. Kier, Rev. Comput. Chem. 1991, 2, 367 (10.1002/9780470125793.ch9); radii as a reprint gives them |
| `kier_flexibility` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | Kier's flexibility kappa_alpha_1 kappa_alpha_2 / n | L. B. Kier, Quant. Struct.-Act. Relat. 1989, 8, 221 (10.1002/qsar.19890080307) |
| `topological_radius` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | smallest topological eccentricity | M. Petitjean, J. Chem. Inf. Comput. Sci. 1992, 32, 331 (10.1021/ci00008a012) |
| `topological_diameter` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | largest topological eccentricity | M. Petitjean, J. Chem. Inf. Comput. Sci. 1992, 32, 331 (10.1021/ci00008a012) |
| `petitjean_index` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | Petitjean's shape index (D - R)/R | M. Petitjean, J. Chem. Inf. Comput. Sci. 1992, 32, 331 (10.1021/ci00008a012) |
| `eccentric_connectivity` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | sum of degree times eccentricity | V. Sharma, R. Goswami, A. K. Madan, J. Chem. Inf. Comput. Sci. 1997, 37, 273 (10.1021/ci960049h) |
| `schultz_mti` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | Schultz molecular topological index | H. P. Schultz, J. Chem. Inf. Comput. Sci. 1989, 29, 227 (10.1021/ci00063a012) |
| `hosoya_z` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | Hosoya's Z: sets of non-adjacent bonds, the empty set included | H. Hosoya, Bull. Chem. Soc. Jpn. 1971, 44, 2332 (10.1246/bcsj.44.2332) |
| `kirchhoff` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | Kirchhoff index: sum of the resistance distances | D. J. Klein, M. Randic, J. Math. Chem. 1993, 12, 81 (10.1007/BF01164627); I. Gutman, B. Mohar, J. Chem. Inf. Comput. Sci. 1996, 36, 982 (10.1021/ci960007t) |
| `estrada_index` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | Estrada index: sum of exp of the adjacency eigenvalues | E. Estrada, Chem. Phys. Lett. 2000, 319, 713 (10.1016/S0009-2614(00)00158-5) |
| `path_counts` | topological | molecule |  (1, 2, 3, 4, 5, 6, 7, 8, 9, 10) | piecewise constant (bond graph) | none (bond graph) | feature | - | simple paths of 1 to 10 bonds | G. Ruecker, C. Ruecker, J. Chem. Inf. Comput. Sci. 1993, 33, 683 (10.1021/ci00015a005) |
| `total_path_count` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | all simple paths of one bond or more | G. Ruecker, C. Ruecker, J. Chem. Inf. Comput. Sci. 1993, 33, 683 (10.1021/ci00015a005) |
| `total_walk_count` | topological | molecule | - | piecewise constant (bond graph) | none (bond graph) | feature | - | total walk count: molecular walk counts of 1 to n-1 bonds | G. Ruecker, C. Ruecker, J. Chem. Inf. Comput. Sci. 1993, 33, 683 (10.1021/ci00015a005) |
| `information_content` | topological | molecule |  (0, 1, 2, 3, 4, 5) | piecewise constant (bond graph) | none (bond graph) | feature | - | information content IC of the neighbourhoods of order 0-5 (hydrogen-filled graph) | S. C. Basak, A. B. Roy, J. J. Ghosh, Proc. 2nd Int. Conf. Math. Model. 1979, 2, 851; V. R. Magnuson, D. K. Harriss, S. C. Basak, Stud. Phys. Theor. Chem. 1983, 28, 178 |
| `structural_information` | topological | molecule |  (0, 1, 2, 3, 4, 5) | piecewise constant (bond graph) | none (bond graph) | feature | - | structural information content IC / log2 n | S. C. Basak, A. B. Roy, J. J. Ghosh, Proc. 2nd Int. Conf. Math. Model. 1979, 2, 851; V. R. Magnuson, D. K. Harriss, S. C. Basak, Stud. Phys. Theor. Chem. 1983, 28, 178 |
| `complementary_information` | topological | molecule |  (0, 1, 2, 3, 4, 5) | piecewise constant (bond graph) | none (bond graph) | feature | - | complementary information content log2 n - IC | S. C. Basak, A. B. Roy, J. J. Ghosh, Proc. 2nd Int. Conf. Math. Model. 1979, 2, 851; V. R. Magnuson, D. K. Harriss, S. C. Basak, Stud. Phys. Theor. Chem. 1983, 28, 178 |
| `bonding_information` | topological | molecule |  (0, 1, 2, 3, 4, 5) | piecewise constant (bond graph) | none (bond graph) | feature | - | bonding information content IC / log2 q (q: sum of the bond orders) | S. C. Basak, A. B. Roy, J. J. Ghosh, Proc. 2nd Int. Conf. Math. Model. 1979, 2, 851; V. R. Magnuson, D. K. Harriss, S. C. Basak, Stud. Phys. Theor. Chem. 1983, 28, 178 |
| `ats_mass` | autocorrelation | molecule | u^2 (0, 1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Moreau-Broto autocorrelation of the atomic masses, lags 0-8 | G. Moreau, P. Broto, Nouv. J. Chim. 1980, 4, 359; 757 |
| `ats_volume` | autocorrelation | molecule | angstrom^6 (0, 1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Moreau-Broto autocorrelation of the van der Waals volumes | G. Moreau, P. Broto, Nouv. J. Chim. 1980, 4, 359; 757 |
| `ats_electronegativity` | autocorrelation | molecule |  (0, 1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Moreau-Broto autocorrelation of the Sanderson electronegativities | G. Moreau, P. Broto, Nouv. J. Chim. 1980, 4, 359; 757 |
| `ats_polarizability` | autocorrelation | molecule | angstrom^6 (0, 1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Moreau-Broto autocorrelation of the polarizabilities | G. Moreau, P. Broto, Nouv. J. Chim. 1980, 4, 359; 757 |
| `moran_mass` | autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Moran's coefficient of the atomic masses, lags 1-8 | P. A. P. Moran, Biometrika 1950, 37, 17 (10.1093/biomet/37.1-2.17) |
| `moran_volume` | autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Moran's coefficient of the van der Waals volumes | P. A. P. Moran, Biometrika 1950, 37, 17 (10.1093/biomet/37.1-2.17) |
| `moran_electronegativity` | autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Moran's coefficient of the Sanderson electronegativities | P. A. P. Moran, Biometrika 1950, 37, 17 (10.1093/biomet/37.1-2.17) |
| `moran_polarizability` | autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Moran's coefficient of the polarizabilities | P. A. P. Moran, Biometrika 1950, 37, 17 (10.1093/biomet/37.1-2.17) |
| `geary_mass` | autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Geary's coefficient of the atomic masses, lags 1-8 | R. C. Geary, The Incorporated Statistician 1954, 5, 115 (10.2307/2986645) |
| `geary_volume` | autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Geary's coefficient of the van der Waals volumes | R. C. Geary, The Incorporated Statistician 1954, 5, 115 (10.2307/2986645) |
| `geary_electronegativity` | autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Geary's coefficient of the Sanderson electronegativities | R. C. Geary, The Incorporated Statistician 1954, 5, 115 (10.2307/2986645) |
| `geary_polarizability` | autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | piecewise constant (bond graph) | none (bond graph) | feature | - | Geary's coefficient of the polarizabilities | R. C. Geary, The Incorporated Statistician 1954, 5, 115 (10.2307/2986645) |
| `bcut_mass` | bcut | molecule | u (high, low) | piecewise constant (bond graph) | none (bond graph) | feature | - | highest and lowest eigenvalues of the Burden matrix with the atomic masses | F. R. Burden, J. Chem. Inf. Comput. Sci. 1989, 29, 225 (10.1021/ci00063a011); R. S. Pearlman, K. M. Smith, Perspect. Drug Discov. Des. 1998, 9-11, 339 (10.1023/A:1027232610247) |
| `bcut_volume` | bcut | molecule | angstrom^3 (high, low) | piecewise constant (bond graph) | none (bond graph) | feature | - | BCUT with the van der Waals volumes | F. R. Burden, J. Chem. Inf. Comput. Sci. 1989, 29, 225 (10.1021/ci00063a011); R. S. Pearlman, K. M. Smith, Perspect. Drug Discov. Des. 1998, 9-11, 339 (10.1023/A:1027232610247) |
| `bcut_electronegativity` | bcut | molecule |  (high, low) | piecewise constant (bond graph) | none (bond graph) | feature | - | BCUT with the Sanderson electronegativities | F. R. Burden, J. Chem. Inf. Comput. Sci. 1989, 29, 225 (10.1021/ci00063a011); R. S. Pearlman, K. M. Smith, Perspect. Drug Discov. Des. 1998, 9-11, 339 (10.1023/A:1027232610247) |
| `bcut_polarizability` | bcut | molecule | angstrom^3 (high, low) | piecewise constant (bond graph) | none (bond graph) | feature | - | BCUT with the polarizabilities | F. R. Burden, J. Chem. Inf. Comput. Sci. 1989, 29, 225 (10.1021/ci00063a011); R. S. Pearlman, K. M. Smith, Perspect. Drug Discov. Des. 1998, 9-11, 339 (10.1023/A:1027232610247) |
| `radius_of_gyration` | shape | atoms | angstrom | smooth | AD | CV, objective, feature | - | mass-weighted radius of gyration | J. A. Aronovitz, D. R. Nelson, J. Physique 1986, 47, 1445; J. Rudnick, G. Gaspari, J. Phys. A 1986, 19, L191 (10.1088/0305-4470/19/4/004); D. N. Theodorou, U. W. Suter, Macromolecules 1985, 18, 1206 (10.1021/ma00148a028) |
| `principal_moments` | shape | atoms | u angstrom^2 (1, 2, 3) | not where two moments are equal | AD | feature | - | principal moments of inertia, ascending | principal moments of the inertia tensor |
| `npr1` | shape | atoms | - | not where I2 = I3 or at a single point | AD | CV, objective, feature | - | normalized principal moment ratio I1/I3 | W. H. B. Sauer, M. K. Schwarz, J. Chem. Inf. Comput. Sci. 2003, 43, 987 (10.1021/ci025599w) |
| `npr2` | shape | atoms | - | not where two moments are equal | AD | CV, objective, feature | - | normalized principal moment ratio I2/I3 | W. H. B. Sauer, M. K. Schwarz, J. Chem. Inf. Comput. Sci. 2003, 43, 987 (10.1021/ci025599w) |
| `asphericity` | shape | atoms | - | smooth | AD | CV, objective, feature | - | asphericity of the mass-weighted gyration tensor (0 sphere, 1/4 disc, 1 rod) | J. A. Aronovitz, D. R. Nelson, J. Physique 1986, 47, 1445; J. Rudnick, G. Gaspari, J. Phys. A 1986, 19, L191 (10.1088/0305-4470/19/4/004); D. N. Theodorou, U. W. Suter, Macromolecules 1985, 18, 1206 (10.1021/ma00148a028) |
| `eccentricity` | shape | atoms | - | not where I1 or I3 is degenerate | AD | feature | - | eccentricity sqrt(I3^2 - I1^2)/I3 | R. Todeschini, V. Consonni, Handbook of Molecular Descriptors (Wiley-VCH, 2000) (10.1002/9783527613106); to verify |
| `spherocity` | shape | atoms | - | not where the smallest eigenvalue is degenerate | AD | feature | - | spherocity 3 l1/(l1 + l2 + l3) of the unweighted gyration tensor | R. Todeschini, V. Consonni, Handbook of Molecular Descriptors (Wiley-VCH, 2000) (10.1002/9783527613106); to verify |
| `inertial_shape_factor` | shape | atoms | 1/(u angstrom^2) | not where two moments are equal; none for linear molecules | AD | feature | - | inertial shape factor I2/(I1 I3) | R. Todeschini, V. Consonni, Handbook of Molecular Descriptors (Wiley-VCH, 2000) (10.1002/9783527613106); to verify |
| `gravitational_index` | shape | atoms | u^2/angstrom^2 | smooth | AD | feature | - | gravitational index over all pairs of atoms | the all-pairs variant of the gravitational index of A. R. Katritzky et al., J. Phys. Chem. 1996, 100, 10400 (10.1021/jp953224q); its source to verify |
| `gravitational_bonds` | shape | pairs | u^2/angstrom^2 | smooth | AD | feature | - | gravitational index over the bonded pairs | A. R. Katritzky, L. Mu, V. S. Lobanov, M. Karelson, J. Phys. Chem. 1996, 100, 10400 (10.1021/jp953224q) |
| `geometric_radius` | shape | atoms | angstrom | smooth | AD | feature | beta=100 | geometric radius: smallest geometric eccentricity (smooth extrema) | the geometric eccentricities, as the topological radius and diameter in three dimensions; Petitjean's coefficient (J. Chem. Inf. Comput. Sci. 1992, 32, 331, 10.1021/ci00008a012; not read) may use the smallest enclosing sphere instead |
| `geometric_diameter` | shape | atoms | angstrom | smooth | AD | feature | beta=100 | geometric diameter: largest interatomic distance (smooth maximum) | the geometric eccentricities, as the topological radius and diameter in three dimensions; Petitjean's coefficient (J. Chem. Inf. Comput. Sci. 1992, 32, 331, 10.1021/ci00008a012; not read) may use the smallest enclosing sphere instead |
| `geometric_shape_index` | shape | atoms | - | smooth | AD | feature | beta=100 | geometric shape coefficient (D - R)/R | the geometric eccentricities, as the topological radius and diameter in three dimensions; Petitjean's coefficient (J. Chem. Inf. Comput. Sci. 1992, 32, 331, 10.1021/ci00008a012; not read) may use the smallest enclosing sphere instead |
| `morse` | morse | atoms |  (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31) | smooth | AD | feature | - | unweighted 3D-MoRSE code at s = 0..31 per angstrom | J. H. Schuur, P. Selzer, J. Gasteiger, J. Chem. Inf. Comput. Sci. 1996, 36, 334 (10.1021/ci950164c) |
| `morse_mass` | morse | atoms | u^2 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31) | smooth | AD | feature | - | 3D-MoRSE code weighted by the atomic masses | J. H. Schuur, P. Selzer, J. Gasteiger, J. Chem. Inf. Comput. Sci. 1996, 36, 334 (10.1021/ci950164c) |
| `rdf` | rdf | atoms |  (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5) | smooth | AD | feature | b=28.002852 | unweighted radial distribution function code at R = 1.0..15.5 angstrom | M. C. Hemmer, V. Steinhauer, J. Gasteiger, Vib. Spectrosc. 1999, 19, 151 (10.1016/S0924-2031(99)00014-4); grid and B of this crate |
| `ats_mulliken` | electronic-autocorrelation | molecule | e^2 (0, 1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Moreau-Broto autocorrelation of the Mulliken charges, lags 0-8 | G. Moreau, P. Broto, Nouv. J. Chim. 1980, 4, 359; 757 |
| `ats_loewdin` | electronic-autocorrelation | molecule | e^2 (0, 1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Moreau-Broto autocorrelation of the Loewdin charges | G. Moreau, P. Broto, Nouv. J. Chim. 1980, 4, 359; 757 |
| `ats_fukui_plus` | electronic-autocorrelation | molecule | e^2 (0, 1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Moreau-Broto autocorrelation of the condensed Fukui functions f+ (needs the ions; not differentiated) | G. Moreau, P. Broto, Nouv. J. Chim. 1980, 4, 359; 757 |
| `ats_fukui_minus` | electronic-autocorrelation | molecule | e^2 (0, 1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Moreau-Broto autocorrelation of the condensed Fukui functions f- (needs the ions; not differentiated) | G. Moreau, P. Broto, Nouv. J. Chim. 1980, 4, 359; 757 |
| `moran_mulliken` | electronic-autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Moran's coefficient of the Mulliken charges, lags 1-8 | P. A. P. Moran, Biometrika 1950, 37, 17 (10.1093/biomet/37.1-2.17) |
| `moran_loewdin` | electronic-autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Moran's coefficient of the Loewdin charges | P. A. P. Moran, Biometrika 1950, 37, 17 (10.1093/biomet/37.1-2.17) |
| `moran_fukui_plus` | electronic-autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Moran's coefficient of f+ (not differentiated) | P. A. P. Moran, Biometrika 1950, 37, 17 (10.1093/biomet/37.1-2.17) |
| `moran_fukui_minus` | electronic-autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Moran's coefficient of f- (not differentiated) | P. A. P. Moran, Biometrika 1950, 37, 17 (10.1093/biomet/37.1-2.17) |
| `geary_mulliken` | electronic-autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Geary's coefficient of the Mulliken charges, lags 1-8 | R. C. Geary, The Incorporated Statistician 1954, 5, 115 (10.2307/2986645) |
| `geary_loewdin` | electronic-autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Geary's coefficient of the Loewdin charges | R. C. Geary, The Incorporated Statistician 1954, 5, 115 (10.2307/2986645) |
| `geary_fukui_plus` | electronic-autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Geary's coefficient of f+ (not differentiated) | R. C. Geary, The Incorporated Statistician 1954, 5, 115 (10.2307/2986645) |
| `geary_fukui_minus` | electronic-autocorrelation | molecule |  (1, 2, 3, 4, 5, 6, 7, 8) | smooth where the electronic state does not change character | finite differences | feature | - | Geary's coefficient of f- (not differentiated) | R. C. Geary, The Incorporated Statistician 1954, 5, 115 (10.2307/2986645) |
| `bcut_mulliken` | electronic-bcut | molecule | e (high, low) | smooth where the electronic state does not change character | finite differences | feature | - | BCUT with the Mulliken charges of the heavy atoms (their hydrogens' added) | F. R. Burden, J. Chem. Inf. Comput. Sci. 1989, 29, 225 (10.1021/ci00063a011); R. S. Pearlman, K. M. Smith, Perspect. Drug Discov. Des. 1998, 9-11, 339 (10.1023/A:1027232610247) |
| `bcut_loewdin` | electronic-bcut | molecule | e (high, low) | smooth where the electronic state does not change character | finite differences | feature | - | BCUT with the Loewdin charges of the heavy atoms (their hydrogens' added) | F. R. Burden, J. Chem. Inf. Comput. Sci. 1989, 29, 225 (10.1021/ci00063a011); R. S. Pearlman, K. M. Smith, Perspect. Drug Discov. Des. 1998, 9-11, 339 (10.1023/A:1027232610247) |
| `bcut_fukui_plus` | electronic-bcut | molecule | e (high, low) | smooth where the electronic state does not change character | finite differences | feature | - | BCUT with f+ of the heavy atoms (their hydrogens' added; not differentiated) | F. R. Burden, J. Chem. Inf. Comput. Sci. 1989, 29, 225 (10.1021/ci00063a011); R. S. Pearlman, K. M. Smith, Perspect. Drug Discov. Des. 1998, 9-11, 339 (10.1023/A:1027232610247) |
| `bcut_fukui_minus` | electronic-bcut | molecule | e (high, low) | smooth where the electronic state does not change character | finite differences | feature | - | BCUT with f- of the heavy atoms (their hydrogens' added; not differentiated) | F. R. Burden, J. Chem. Inf. Comput. Sci. 1989, 29, 225 (10.1021/ci00063a011); R. S. Pearlman, K. M. Smith, Perspect. Drug Discov. Des. 1998, 9-11, 339 (10.1023/A:1027232610247) |
| `morse_loewdin` | electronic-morse | molecule | e^2 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31) | smooth where the electronic state does not change character | finite differences | feature | - | 3D-MoRSE code weighted by the Loewdin charges | J. H. Schuur, P. Selzer, J. Gasteiger, J. Chem. Inf. Comput. Sci. 1996, 36, 334 (10.1021/ci950164c) |
| `ppsa1` | cpsa | molecule | angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | partial positive surface area (Loewdin charges, solvent-accessible areas) | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `ppsa2` | cpsa | molecule | e angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | PPSA-1 times the total positive charge | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `ppsa3` | cpsa | molecule | e angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | charge-weighted partial positive surface area | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `pnsa1` | cpsa | molecule | angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | partial negative surface area | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `pnsa2` | cpsa | molecule | e angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | PNSA-1 times the total negative charge | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `pnsa3` | cpsa | molecule | e angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | charge-weighted partial negative surface area | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `dpsa1` | cpsa | molecule | angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | PPSA-1 - PNSA-1 | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `dpsa2` | cpsa | molecule | e angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | PPSA-2 - PNSA-2 | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `dpsa3` | cpsa | molecule | e angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | PPSA-3 - PNSA-3 | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `fpsa1` | cpsa | molecule | - | smooth where the electronic state does not change character | finite differences | feature | - | PPSA-1 / total area | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `fpsa2` | cpsa | molecule | e | smooth where the electronic state does not change character | finite differences | feature | - | PPSA-2 / total area | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `fpsa3` | cpsa | molecule | e | smooth where the electronic state does not change character | finite differences | feature | - | PPSA-3 / total area | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `fnsa1` | cpsa | molecule | - | smooth where the electronic state does not change character | finite differences | feature | - | PNSA-1 / total area | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `fnsa2` | cpsa | molecule | e | smooth where the electronic state does not change character | finite differences | feature | - | PNSA-2 / total area | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `fnsa3` | cpsa | molecule | e | smooth where the electronic state does not change character | finite differences | feature | - | PNSA-3 / total area | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `wpsa1` | cpsa | molecule | angstrom^4 | smooth where the electronic state does not change character | finite differences | feature | - | PPSA-1 times total area / 1000 | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `wpsa2` | cpsa | molecule | e angstrom^4 | smooth where the electronic state does not change character | finite differences | feature | - | PPSA-2 times total area / 1000 | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `wpsa3` | cpsa | molecule | e angstrom^4 | smooth where the electronic state does not change character | finite differences | feature | - | PPSA-3 times total area / 1000 | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `wnsa1` | cpsa | molecule | angstrom^4 | smooth where the electronic state does not change character | finite differences | feature | - | PNSA-1 times total area / 1000 | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `wnsa2` | cpsa | molecule | e angstrom^4 | smooth where the electronic state does not change character | finite differences | feature | - | PNSA-2 times total area / 1000 | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `wnsa3` | cpsa | molecule | e angstrom^4 | smooth where the electronic state does not change character | finite differences | feature | - | PNSA-3 times total area / 1000 | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `rpcg` | cpsa | molecule | - | smooth where the electronic state does not change character | finite differences | feature | - | relative positive charge: most positive charge / total positive charge | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `rncg` | cpsa | molecule | - | smooth where the electronic state does not change character | finite differences | feature | - | relative negative charge: most negative charge / total negative charge | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `rpcs` | cpsa | molecule | angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | area of the most positive atom times RPCG | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `rncs` | cpsa | molecule | angstrom^2 | smooth where the electronic state does not change character | finite differences | feature | - | area of the most negative atom times RNCG | D. T. Stanton, P. C. Jurs, Anal. Chem. 1990, 62, 2323 (10.1021/ac00220a013); PPSA-2, RPCS, WPSA as secondary sources state them, to verify |
| `charge_stats_mulliken` | charge-statistics | molecule | e (max, min, positive, negative, absolute, mean_absolute, polarity) | smooth where the electronic state does not change character | finite differences | feature | - | Mulliken charges: max, min, sums of positive, negative, absolute, mean absolute, polarity max - min | M. Karelson, V. S. Lobanov, A. R. Katritzky, Chem. Rev. 1996, 96, 1027 (10.1021/cr950202r) |
| `charge_stats_loewdin` | charge-statistics | molecule | e (max, min, positive, negative, absolute, mean_absolute, polarity) | smooth where the electronic state does not change character | finite differences | feature | - | the same of the Loewdin charges | M. Karelson, V. S. Lobanov, A. R. Katritzky, Chem. Rev. 1996, 96, 1027 (10.1021/cr950202r) |
| `koopmans_ip` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | ionization potential -e_HOMO (Koopmans) | T. Koopmans, Physica 1934, 1, 104 (10.1016/S0031-8914(34)90011-2); R. G. Parr, R. G. Pearson, J. Am. Chem. Soc. 1983, 105, 7512 (10.1021/ja00364a005) |
| `koopmans_ea` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | electron affinity -e_LUMO (Koopmans) | T. Koopmans, Physica 1934, 1, 104 (10.1016/S0031-8914(34)90011-2); R. G. Parr, R. G. Pearson, J. Am. Chem. Soc. 1983, 105, 7512 (10.1021/ja00364a005) |
| `koopmans_hardness` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | hardness e_LUMO - e_HOMO | T. Koopmans, Physica 1934, 1, 104 (10.1016/S0031-8914(34)90011-2); R. G. Parr, R. G. Pearson, J. Am. Chem. Soc. 1983, 105, 7512 (10.1021/ja00364a005) |
| `koopmans_chemical_potential` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | chemical potential (e_HOMO + e_LUMO)/2 | T. Koopmans, Physica 1934, 1, 104 (10.1016/S0031-8914(34)90011-2); R. G. Parr, R. G. Pearson, J. Am. Chem. Soc. 1983, 105, 7512 (10.1021/ja00364a005) |
| `koopmans_electrophilicity` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | electrophilicity mu^2/(2 eta) of the orbital energies | R. G. Parr, L. v. Szentpaly, S. Liu, J. Am. Chem. Soc. 1999, 121, 1922 (10.1021/ja983494x) |
| `softness` | reactivity | molecule | 1/ev | smooth where the electronic state does not change character | finite differences | feature | - | global softness 1/(IP - EA) (vertical; not differentiated) | W. Yang, W. J. Mortier, J. Am. Chem. Soc. 1986, 108, 5708 (10.1021/ja00279a008) |
| `max_charge_transfer` | reactivity | molecule | - | smooth where the electronic state does not change character | finite differences | feature | - | largest uptake of electrons -mu/eta (vertical; not differentiated) | R. G. Parr, L. v. Szentpaly, S. Liu, J. Am. Chem. Soc. 1999, 121, 1922 (10.1021/ja983494x) |
| `electron_donating_power` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | omega- = (3 IP + EA)^2 / (16 (IP - EA)) (vertical; not differentiated) | J. L. Gazquez, A. Cedillo, A. Vela, J. Phys. Chem. A 2007, 111, 1966 (10.1021/jp065459f) |
| `electron_accepting_power` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | omega+ = (IP + 3 EA)^2 / (16 (IP - EA)) (vertical; not differentiated) | J. L. Gazquez, A. Cedillo, A. Vela, J. Phys. Chem. A 2007, 111, 1966 (10.1021/jp065459f) |
| `electrofugality` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | electrofugality IP + omega (vertical; not differentiated) | P. W. Ayers, J. S. M. Anderson, L. J. Bartolotti, Int. J. Quantum Chem. 2005, 101, 520 (10.1002/qua.20307) |
| `nucleofugality` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | nucleofugality -EA + omega (vertical; not differentiated) | P. W. Ayers, J. S. M. Anderson, L. J. Bartolotti, Int. J. Quantum Chem. 2005, 101, 520 (10.1002/qua.20307) |
| `homo_minus_1` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | energy of the orbital below the HOMO | the orbitals |
| `homo_minus_2` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | energy of the second orbital below the HOMO | the orbitals |
| `lumo_plus_1` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | energy of the orbital above the LUMO | the orbitals |
| `lumo_plus_2` | reactivity | molecule | ev | smooth where the electronic state does not change character | finite differences | feature | - | energy of the second orbital above the LUMO | the orbitals |
| `local_softness_plus` | reactivity | atom | 1/ev | smooth where the electronic state does not change character | finite differences | feature | - | local softness s+ = S f+ of an atom (not differentiated) | W. Yang, W. J. Mortier, J. Am. Chem. Soc. 1986, 108, 5708 (10.1021/ja00279a008) |
| `local_softness_minus` | reactivity | atom | 1/ev | smooth where the electronic state does not change character | finite differences | feature | - | local softness s- = S f- of an atom (not differentiated) | W. Yang, W. J. Mortier, J. Am. Chem. Soc. 1986, 108, 5708 (10.1021/ja00279a008) |
| `philicity_plus` | reactivity | atom | ev | smooth where the electronic state does not change character | finite differences | feature | - | local electrophilicity omega f+ of an atom (not differentiated) | P. K. Chattaraj, B. Maiti, U. Sarkar, J. Phys. Chem. A 2003, 107, 4973 (10.1021/jp034707u) |
| `philicity_minus` | reactivity | atom | ev | smooth where the electronic state does not change character | finite differences | feature | - | local nucleophilic philicity omega f- of an atom (not differentiated) | P. K. Chattaraj, B. Maiti, U. Sarkar, J. Phys. Chem. A 2003, 107, 4973 (10.1021/jp034707u) |
<!-- registry table: end -->
