# Algorithms and their provenance

This file records, area by area, the publication that each implemented method follows and the
place in the repository where that source is recorded. It only repeats citations that already
exist in the tree; it does not add references that the documentation does not contain. Where the
repository names a method without a full citation, or implements a method without citing one, the
entry says so and the gap is collected at the end.

Line references are to the files of this release and are given as `file:line`. Parameter tables
and model Hessians have their own record in
[DISPERSION_AND_PARAMETERS.md](DISPERSION_AND_PARAMETERS.md); the programs whose definitions were
followed for the geodesic interpolation and the direct MaxFlux method are in
[GEODESIC_INTERPOLATE.md](GEODESIC_INTERPOLATE.md) and [PYDMF.md](PYDMF.md).

## Geometry optimization

### Hessian updates and step control

- Block (multi-secant) BFGS, SR1, PSB, FSB, and Bofill updates are implemented in
  `opt::update::block`. The documentation describes the formulas and the tests, but cites no
  external publication for them (`docs/source/migration_optimizers.md:7-105`).
- The restricted-step RFO secular equation (`opt::step::rfo_core`) is described from its
  algebra and the scaling used by MultiOptPy (`docs/source/migration_optimizers.md:107-134`);
  no external publication is cited for the equation itself.
- The lowest-mode refinement and the TS-BFGS update added in mopt-rs follow Sella
  (`docs/source/migration_optimizers.md:136-145`, "Hermes et al., J. Chem. Theory Comput.").
  The citation in the tree does not give the volume, year, or page.
- L-BFGS uses the curvature condition and the scaled initial inverse Hessian of the standard
  method (`docs/source/migration_optimizers.md:147-162`); no publication is cited.
- Nonlinear conjugate gradients use a strong Wolfe line search with the Hestenes-Stiefel+,
  Fletcher-Reeves, and Dai-Yuan updates, with the direction reset when it is not a descent
  direction (`docs/source/migration_optimizers.md:172-192`); Gilbert and Nocedal are named for
  the non-negative Hestenes-Stiefel+ variant, the other variants by name only.
- GPMin follows the published method (Garijo del Rio et al. 2019) and ASE's `GPMin`
  (`docs/source/migration_optimizers.md:350`).
- The cone-shaped constrained quasi-Newton method (CCQN) follows Wu and Wang,
  *J. Chem. Theory Comput.* 2025 (`docs/source/migration.md:73`,
  `docs/source/migration_optimizers.md:1020`, `docs/source/benchmarks.md:363`).

### Model Hessians

The models selected by `-modelhess` are recorded with their sources in
[DISPERSION_AND_PARAMETERS.md](DISPERSION_AND_PARAMETERS.md), "MultiOptPy's legacy model Hessian
tables" and the surrounding sections. The documentation of the published and legacy variants is
`docs/source/migration_optimizers.md:937-1035`.

- Lindh's model: Lindh 1995, as described in `docs/source/migration_optimizers.md:950`.
- Swart's model: M. Swart, F. M. Bickelhaupt, *Int. J. Quantum Chem.* 2006
  (`third_party/DISPERSION_AND_PARAMETERS.md:93`).
- UFF: A. K. Rappe, C. J. Casewit, K. S. Colwell, W. A. Goddard III, W. M. Skiff,
  *J. Am. Chem. Soc.* 1992, 114, 10024 (`third_party/DISPERSION_AND_PARAMETERS.md:10-14`).
- D3: S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* 2010, 132, 154104
  (`third_party/DISPERSION_AND_PARAMETERS.md:110`).
- D4 and EEQ: E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer, S. Spicher, C. Bannwarth,
  S. Grimme, *J. Chem. Phys.* 2019, 150, 154122; E. Caldeweyher, C. Bannwarth, S. Grimme,
  *J. Chem. Phys.* 2017, 147, 034112 (`third_party/DISPERSION_AND_PARAMETERS.md:128-131`).
- The `xtb_*` variants are xtb's models, listed at
  `docs/source/migration_optimizers.md:941-943`.

### Coordinates

- Primitive internal coordinates, the linear-bend complements, and the delocalized internal
  coordinates are described in `docs/source/coordinate_systems.md:12-30` and
  `docs/source/migration_optimizers.md:673-737`.
- The linear-chain schemes are Bakken and Helgaker, *J. Chem. Phys.* 2002, 117, 9160; the
  dihedrals that skip linear atoms are those of geomeTRIC, Wang and Song, *J. Chem. Phys.* 2016,
  144 (`docs/source/coordinate_systems.md:20-22`).
- The translation-rotation internal coordinates are Billeter, Turner, Thiel,
  *Phys. Chem. Chem. Phys.* 2000, 2 (`docs/source/migration_optimizers.md:737`).
- The variable-cell weight follows Gubler et al. 2023 ("variable cell shape geometry
  optimization", *J. Comput. Phys. X* 2023, 17, 100131;
  `docs/source/migration_optimizers.md:770`, `docs/source/cli_reference.md:157`).

## Reaction paths and interpolation

- Nudged elastic band and its variants: the band and dimer publications are Henkelman and
  Jónsson, *J. Chem. Phys.* 1999, 111, 7010, and Heyden, Bell, Keil, *J. Chem. Phys.* 2005,
  123, 224101 and Kästner, Sherwood, *J. Chem. Phys.* 2008, 128, 014106
  (`third_party/TWO_STRUCTURE_SEARCHES.md:18-22`).
- Locally updated planes (LUP): Elber and Ulitsky, *J. Chem. Phys.* 1990, 92, 1510
  (`docs/source/reaction_paths.md:115`, `docs/source/cli_reference.md:176`).
- Quadratic string method: the CLI help cites *J. Chem. Phys.* 124, 054109 (2006) without
  authors (`docs/source/cli_reference.md:183-184`).
- Adaptive NEB: the CLI help cites *J. Chem. Phys.* 117, 4651 (2002) without authors
  (`docs/source/cli_reference.md:185`).
- Doubly nudged elastic band (DNEB), nudged elastic stiffness band (NESB), and the
  Onsager-Machlup action method appear in the CLI help with journal, volume, and year only
  (`docs/source/cli_reference.md:175`, `:179-180`).
- Growing string method (GSM): Peters et al. 2004 and Zimmerman 2013
  (`docs/source/cli_reference.md:366`); the full references are in
  `third_party/TWO_STRUCTURE_SEARCHES.md:45-47`.
- Freezing string method (FSM): Behn, Zimmerman, Bell, Head-Gordon, *J. Chem. Phys.* 2011, 135,
  224108 (`third_party/TWO_STRUCTURE_SEARCHES.md:51`, `docs/source/migration_paths.md:1223`).
- Double-sphere AFIR (DS-AFIR): Maeda et al., *J. Comput. Chem.* 2018, 39, 233, eqs. 6-10
  (`docs/source/cli_reference.md:370`, `docs/source/reaction_paths.md:739`,
  `third_party/TWO_STRUCTURE_SEARCHES.md:12-14`).
- BITSS: Avis, Panter, Kusumaatmaja, *J. Chem. Phys.* 2022, 157, 124107
  (`docs/source/migration_paths.md:1021`).
- Dimer method: Henkelman and Jónsson, *J. Chem. Phys.* 1999, 111, 7010; rotation from the
  Fourier fit and extrapolated gradient after Heyden, Bell, Keil, *J. Chem. Phys.* 2005, 123,
  224101 and Kästner, Sherwood, *J. Chem. Phys.* 2008, 128, 014106
  (`third_party/TWO_STRUCTURE_SEARCHES.md:17-23`).
- Improved elastic image pair (iEIP): Liu, Qi, Lei, *J. Chem. Theory Comput.* 2023, 19, 2410;
  the image attraction weights follow DS-AFIR (`third_party/TWO_STRUCTURE_SEARCHES.md:5-16`).
- Spring pair, 2PSHS, and ADDF: Ohno and Maeda, *Chem. Phys. Lett.* 2004, 384, 277; Maeda and
  Ohno, *Chem. Phys. Lett.* 2005, 404, 95; Maeda and Ohno, *J. Phys. Chem. A* 2005, 109, 5742
  (`third_party/TWO_STRUCTURE_SEARCHES.md:28-31`).
- Growing Newton trajectory: Quapp, *J. Chem. Phys.* 2005, 122, 174106
  (`third_party/TWO_STRUCTURE_SEARCHES.md:35`).
- Geodesic interpolation: Zhu, Thompson, Martinez, *J. Chem. Phys.* 2019, 150, 164103, and the
  geodesic-interpolate program ([GEODESIC_INTERPOLATE.md](GEODESIC_INTERPOLATE.md)).
- Direct MaxFlux: Koda and Saito, *J. Chem. Theory Comput.* 2024, 20, 2798; the PyDMF
  definitions are in [PYDMF.md](PYDMF.md).
- Direct MaxFlux with the flat-bottom elastic network model: the correlated flat-bottom elastic
  network model reference in `docs/source/cli_reference.md:187` gives only
  *J. Chem. Theory Comput.* 2025, 21, 3513.

## High-index saddles

- High-index optimization-based shrinking dimer (HiOSD): J. Yin, L. Zhang, P. Zhang,
  *SIAM J. Sci. Comput.* 2019, 41, A3576 (`docs/source/high_index_saddles.md:35-37`).
- Gentlest ascent dynamics for `k = 1`: W. E and X. Zhou, *Nonlinearity* 2011, 24, 1831
  (`docs/source/high_index_saddles.md:37`).
- The eigenvalue normalization follows M. T. Chu, M. M. Lin, *SIAM J. Numer. Anal.* 2025, 63,
  2343 (`docs/source/high_index_saddles.md:57`).
- The Rayleigh-quotient update of the directions: the documentation cites *J. Chem. Theory
  Comput.* 2014, 133, 1510, eqs. 16-21, without authors (`docs/source/high_index_saddles.md:67`).
- The gradient-path descent into a saddle: *SIAM J. Sci. Comput.* 2001, 23, 517 (cited without
  authors) and a 2025 paper, DOI 10.1137/25M173212X, arXiv:2502.03694
  (`docs/source/high_index_saddles.md:65`, `:90`).
- Inertia additivity: E. V. Haynsworth, *Linear Algebra Appl.* 1968, 1, 73
  (`docs/source/high_index_saddles.md:236`).
- The climbing-image variants of the band follow Maronsson, Jónsson, Vegge,
  *Phys. Chem. Chem. Phys.* 2012, 14, 2884 (`docs/source/high_index_saddles.md:190`).

## Exploration, networks, and conformer search

- AFIR and SC-AFIR: the documentation records the artificial force induced reaction method in
  `docs/source/mapper_design.md:794-819`; the penalty uses Sato et al.,
  *J. Phys. Chem. A* 2009, 113, 1704 and Maeda, Saito, Morokuma, *J. Phys. Chem. Lett.* 2011,
  2, 852.
- The Avoiding model function for a minimum-energy conical intersection: Maeda, Ohno, Morokuma,
  *Adv. Phys. Chem.* 2012, 268124 (`docs/source/mapper_design.md:817-819`).
- Goal-directed search with RRT and SC-AFIR: Nakao, Harabuchi, Maeda, Tsuda,
  *Phys. Chem. Chem. Phys.* 2022, DOI 10.1039/d2cp01079h
  (`docs/source/mapper_design.md:435`).
- Missing-connection search: Carr, Trygubenko, Wales, *J. Chem. Phys.* 2005, 122, 234903,
  arXiv:cond-mat/0504785 (`docs/source/mapper_design.md:436`).
- Graph-based exploration with CREST: Pracht, Bohle, Grimme,
  *Phys. Chem. Chem. Phys.* 2020, 22, 7169 (`docs/source/searches.md:72`,
  `docs/source/mapper_design.md:75`).
- Conformer comparison and rotamer tests: CREGEN as above; the conformer generation and
  comparison also follow Grimme, *J. Chem. Theory Comput.* 2019, 15, 2847; Pracht, Bohle,
  Grimme, *Phys. Chem. Chem. Phys.* 2020, 22, 7169; Pracht et al.,
  *J. Chem. Phys.* 2024, 160, 114110 (`docs/source/searches.md:107-108`).
- Systematic rotor search: Chang, Guida, Still, *J. Am. Chem. Soc.* 1989, 111, 4379; Saunders,
  *J. Am. Chem. Soc.* 1987, 109, 3150; Kolossváry and Guida, *J. Am. Chem. Soc.* 1996, 118,
  5011 (`docs/source/searches.md:191-198`).
- Graph-based dihedral driving and the SD/energy-lowering path following in
  `docs/source/mapper.md:112` cite Ohno and Maeda, *Chem. Phys. Lett.* 2004, 384, 277 (ADDF).
- The nanoreactor potential: Wang et al., *Nat. Chem.* 2014, 6, 1044
  (`docs/source/mapper.md:139`, `docs/source/migration_surfaces.md:444`).
- Kinetic network construction from MD frames: McGibbon, Pande, Martinez,
  *J. Chem. Theory Comput.* 2016, 12, 638 (`docs/source/mapper.md:151`).

## Molecular dynamics

The table in [MOLECULAR_DYNAMICS.md](MOLECULAR_DYNAMICS.md) is the primary record. In summary:

- Velocity Verlet: Swope, Andersen, Berens, Wilson, *J. Chem. Phys.* 1982, 76, 637.
- Trotter splitting and Nosé-Hoover chains: Martyna, Tuckerman, Tobias, Klein,
  *Mol. Phys.* 1996, 87, 1117; Martyna, Klein, Tuckerman, *J. Chem. Phys.* 1992, 97, 2635.
- BAOAB: Leimkuhler and Matthews, *Appl. Math. Res. Express* 2013, 34, and
  *J. Chem. Phys.* 2013, 138, 174102.
- Berendsen thermostat and barostat: Berendsen, Postma, van Gunsteren, DiNola, Haak,
  *J. Chem. Phys.* 1984, 81, 3684.
- Canonical velocity rescaling: Bussi, Donadio, Parrinello, *J. Chem. Phys.* 2007, 126, 014101.
- Andersen thermostat: Andersen, *J. Chem. Phys.* 1980, 72, 2384.
- Stochastic cell rescaling: Bernetti and Bussi, *J. Chem. Phys.* 2020, 153, 114107.
- Martyna-Tobias-Klein barostat: Martyna, Tobias, Klein, *J. Chem. Phys.* 1994, 101, 4177;
  Tuckerman, Alejandre, López-Rendón, Jochim, Martyna, *J. Phys. A* 2006, 39, 5629.
- LINCS: Hess, Bekker, Berendsen, Fraaije, *J. Comput. Chem.* 1997, 18, 1463
  (`docs/source/molecular_dynamics.md:419`).
- Path collective variables: Branduardi, Gervasio, Parrinello, *J. Chem. Phys.* 2007, 126,
  054103 (`docs/source/molecular_dynamics.md:409`).
- Wigner initial velocities: Wigner, *Phys. Rep.* 1984, 106, 121
  (`docs/source/molecular_dynamics.md:384`).
- Surface hopping by Zhu-Nakamura theory: Zhu and Nakamura, *J. Chem. Phys.* 1994, 101, 10630;
  Zhu, Kamisaka, Nakamura, *J. Chem. Phys.* 2001, 115, 11036; Ishida, Nanbu, Nakamura,
  *Int. Rev. Phys. Chem.* 2017, 36, 229; the diabatic forces are those of Yu, Xu, Lei, Zhu, Wen,
  *Phys. Chem. Chem. Phys.* 2014, 16, 25883 (`docs/source/molecular_dynamics.md:630-635`,
  `:486`).
- Quantum correction factor: Ramírez, López-Ciudad, Kumar, Marx, *J. Chem. Phys.* 2004, 121
  (`docs/source/molecular_dynamics.md:667`).
- Thermal conductivity and Green-Kubo: Evans, *Phys. Rev. A* 1986, 34, 1449; Fan et al.,
  *Phys. Rev. B* 2015, 92, 094301; Müller-Plathe, *J. Chem. Phys.* 1997, 106
  (`docs/source/molecular_dynamics.md:683`, `:696`, `:729`).
- Block-average errors: Flyvbjerg and Petersen, *J. Chem. Phys.* 1989, 91, 461; Lee et al.,
  *Phys. Rev. E* 2011, 83, 066706 (`docs/source/molecular_dynamics.md:325-326`).
- Fast Fourier transform of the velocity autocorrelation: Kneller et al.,
  *Comput. Phys. Commun.* 1995, 91, 191 (`docs/source/molecular_dynamics.md:336`).
- Finite-size correction of diffusion: Yeh and Hummer, *J. Phys. Chem. B* 2004, 108, 15873
  (`docs/source/molecular_dynamics.md:749`).

## Vibrations and thermochemistry

- Harmonic frequencies, the quasi-RRHO treatment, and the thermochemistry are those of
  `freqmain`; the documentation describes them in `docs/source/vibrations.md` without a single
  external reference for the whole.
- VPT2, VSCF, and the Fermi-resonance test are described at
  `docs/source/vibrations.md:162-180`; the resonance test is attributed to "Martin et al."
  without a full citation.
- The reaction-path Hamiltonian is attributed to Miller, Handy, and Adams
  (`docs/source/vibrations.md:361-367`) without a full citation.
- Small-curvature tunnelling: Lu et al., *Comput. Phys. Commun.* 1992, 71, 235 and Liu et al.,
  *J. Am. Chem. Soc.* 1993, 115, 2408 (`docs/source/vibrations.md:420`,
  `docs/source/kinetics.md:86`).
- Natural reaction orbitals: Ebisawa et al., *Phys. Chem. Chem. Phys.* 2022, 24, 3532
  (`docs/source/vibrations.md:483`, `docs/source/cli_reference.md:695`).
- Compliance constants: Sexton, Kraka, Freindorf, Cremer, *J. Chem. Theory Comput.* 2016, 12,
  650 (`docs/source/vibrations.md:398`).
- Electronic circular dichroism and the excited-state analysis: Singh, Chattaraj,
  *Phys. Chem. Chem. Phys.* 2018, 20, 14211 (`docs/source/vibrations.md:506`).

## Kinetics

- Transition-state theory: Eyring, *J. Chem. Phys.* 1935, 3, 107; Wigner,
  *Trans. Faraday Soc.* 1938, 34, 29 (`docs/source/kinetics_beyond_tst.md:1344`).
- Wigner tunnelling correction: Wigner, *Z. Phys. Chem. B* 1932, 19, 203
  (`docs/source/kinetics_beyond_tst.md:1348`).
- Eckart and Skodje-Truhlar barriers: Eckart, *Phys. Rev.* 1930, 35, 1303; Johnston and
  Heicklen, *J. Phys. Chem.* 1962, 66, 532; Skodje and Truhlar, *J. Phys. Chem.* 1981, 85, 624
  (`docs/source/kinetics_beyond_tst.md:1349-1350`).
- Bell's tunnelling: Bell, *Trans. Faraday Soc.* 1959, 55, 1, and *The Tunnel Effect in
  Chemistry*, 1980 (`docs/source/kinetics.md:102`).
- Kramers: Kramers, *Physica* 1940, 7, 284; Hänggi, Talkner, Borkovec, *Rev. Mod. Phys.* 1990,
  62, 251 (`docs/source/kinetics.md:87`).
- Grote-Hynes: Grote and Hynes, *J. Chem. Phys.* 1980, 73, 2715
  (`docs/source/kinetics.md:88`).
- Weak-coupling crossings: Harvey, *Phys. Chem. Chem. Phys.* 2007, 9, 331; Lykhin et al.,
  *Int. J. Quantum Chem.* 2016, 116, 750 (`docs/source/kinetics.md:91`).
- Marcus theory: Marcus, *J. Chem. Phys.* 1952, 20, 359; Marcus, *J. Chem. Phys.* 1956, 24,
  966; Marcus and Sutin, *Biochim. Biophys. Acta* 1985, 811, 265
  (`docs/source/kinetics_beyond_tst.md:1393`, `:1411-1412`).
- Marcus-Levich-Jortner: Jortner, *J. Chem. Phys.* 1976, 64, 4860; Ulstrup and Jortner,
  *J. Chem. Phys.* 1975, 63, 4358 (`docs/source/electron_transfer.md:86-87`).
- Zhu-Nakamura: as in the molecular-dynamics section above (`docs/source/kinetics.md:174`).
- RRKM: Marcus, *J. Chem. Phys.* 1952, 20, 359; Beyer and Swinehart, *Commun. ACM* 1973, 16,
  379; Stein and Rabinovitch, *J. Chem. Phys.* 1973, 58, 2438; Miller,
  *J. Am. Chem. Soc.* 1979, 101, 6810 (`docs/source/kinetics_beyond_tst.md:1394-1395`).
- Troe's fall-off: Troe, *J. Chem. Phys.* 1977, 66, 4745; Pilling and Robertson,
  *Annu. Rev. Phys. Chem.* 2003, 54, 245; Allen, Goldsmith, Green,
  *Phys. Chem. Chem. Phys.* 2012, 14, 1131 (`docs/source/kinetics_beyond_tst.md:1399`).
- Master equation and stochastic simulation: Gillespie, *J. Comput. Phys.* 1976, 22, 403 and
  *J. Phys. Chem.* 1977, 81, 2340; Bortz, Kalos, Lebowitz, *J. Comput. Phys.* 1975, 17, 10
  (`docs/source/kinetics_beyond_tst.md:1444-1446`).
- ROS2 integration: Verwer, Spee, Blom, Hundsdorfer, *SIAM J. Sci. Comput.* 1999, 20, 1456
  (`docs/source/kinetics.md:361`).
- Rare-event / RCMC: Sumiya, Nagahata, Komatsuzaki, Taketsugu, Maeda,
  *J. Phys. Chem. A* 2015, 119, 11641; Iwata, Oki, Sakaue,
  *SIAM J. Sci. Comput.* 2026, 48, A261 (`docs/source/kinetics_beyond_tst.md:1334-1337`).
- Markov state models: Prinz et al., *J. Chem. Phys.* 2011, 134, 174105
  (`docs/source/kinetics.md:664`).
- Branching and autoxidation: Lee and Goodman, *J. Am. Chem. Soc.* 2020, 142, 9210;
  *Org. Biomol. Chem.* 2021, 19, 3940 (`docs/source/kinetics_beyond_tst.md:1297`).

## Native potentials and electronic structure

Parameter provenance is in [DISPERSION_AND_PARAMETERS.md](DISPERSION_AND_PARAMETERS.md); the
method sources are:

- Lennard-Jones with UFF noble-gas parameters: Rappe et al., *J. Am. Chem. Soc.* 1992, 114,
  10024 (`third_party/DISPERSION_AND_PARAMETERS.md:8-14`).
- Effective medium theory: Jacobsen, Stoltze, Nørskov, *Surf. Sci.* 1996, 366, 394, as
  tabulated in ASE (`third_party/DISPERSION_AND_PARAMETERS.md:16-22`).
- Embedded-atom method: Daw and Baskes, *Phys. Rev. B* 1984, 29, 2963; the functions and
  parameters of Zhou, Johnson, Wadley, *Phys. Rev. B* 2004, 69, 144113
  (`third_party/DISPERSION_AND_PARAMETERS.md:46`, `:59-62`,
  `docs/source/migration_surfaces.md:44`).
- Modified embedded-atom method: Baskes, *Phys. Rev. B* 1992, 46, 2727, with the screening of
  Baskes, Angelo, and Baskes (`third_party/DISPERSION_AND_PARAMETERS.md:59-62`,
  `docs/source/migration_surfaces.md:121`).
- Tersoff: Tersoff, *Phys. Rev. B* 1988, 38, 9902 and 1989, 39, 5566
  (`third_party/DISPERSION_AND_PARAMETERS.md:35-36`,
  `docs/source/migration_surfaces.md:38`).
- GFN0-xTB: Pracht, Caldeweyher, Ehlert, Grimme, ChemRxiv 2019,
  DOI 10.26434/chemrxiv.8326202.v1, following gfn0-rs
  (`third_party/DISPERSION_AND_PARAMETERS.md:161-163`).
- GFN1-xTB: Grimme, Bannwarth, Shushkov, *J. Chem. Theory Comput.* 2017, 13, 1989
  (`third_party/DISPERSION_AND_PARAMETERS.md:196`).
- GFN-FF: Spicher and Grimme, *Angew. Chem. Int. Ed.* 2020, 59, 15665,
  DOI 10.1002/anie.202004239 (`third_party/DISPERSION_AND_PARAMETERS.md:225-226`).
- g-xTB 2.0.1: Froitzheim, Mueller, Hansen, Grimme, ChemRxiv 2025,
  DOI 10.26434/chemrxiv-2025-bjxvt ([GXTB.md](GXTB.md)).
- Simplified Tamm-Dancoff approximation for the excited states of GFN0-xTB: Grimme,
  *J. Chem. Phys.* 2013, 138, 244104 (`third_party/DISPERSION_AND_PARAMETERS.md:165-171`).
- The excited-state orbital solver uses Davidson's method: Seeger and Pople,
  *J. Chem. Phys.* 1977, 66, 3045; Fukutome, *Int. J. Quantum Chem.* 1981, 20, 955
  (`docs/source/calculators.md:502-503`).
- PBE-D4: the parameters and the dftd4 reference are recorded at
  `third_party/DISPERSION_AND_PARAMETERS.md:128-132`.
- The Müller-Brown surface is named in `docs/source/calculators.md:11` and
  `docs/source/architecture.md:118` without a citation.

## ONIOM

- The subtraction scheme: Svensson et al. 1996; Dapprich et al. 1999
  (`docs/source/oniom.md:10`).
- Electronic embedding: Vreven et al., *J. Chem. Theory Comput.* 2006, 2, 815
  (`docs/source/oniom.md:173`).
- Redistributed charge scheme: Lin and Truhlar, *J. Phys. Chem. A* 2005, 109
  (`docs/source/oniom.md:189`).
- Relaxed model system before every evaluation: Vreven et al., *J. Comput. Chem.* 2003, 24, 760
  (`docs/source/oniom.md:219`).
- The Wilson matrix and its block structure: `docs/source/oniom.md:511` cites
  *Chem. Phys.* 2000, 2, 2177 without authors.
- The preconditioned inverse iteration: Knyazev, *SIAM J. Sci. Comput.* 2001, 23
  (`docs/source/oniom.md:553`).

## Electron transfer

- EDEEL: Mutsuji, Saita, Maeda, *RSC Adv.* 2023, 13, 32097, and chapter 3 of Mutsuji's PhD
  thesis (`docs/source/electron_transfer.md:20-22`).
- GMH coupling: Cave and Newton, *Chem. Phys. Lett.* 1996, 249, 15
  (`docs/source/electron_transfer.md:41`).
- Fragment-orbital and transfer-integral projections: Silva Filho, Salman, Brédas,
  *J. Am. Chem. Soc.* 2006, 128, 9882; Baumeier, Kirkpatrick, Andrienko,
  *Phys. Chem. Chem. Phys.* 2010, 12, 11103 (`docs/source/electron_transfer.md:228-229`).
- Marcus rate and the four-point reorganization energy: Marcus 1952/1956 and Marcus-Sutin as
  above; the HAB11 benchmark structures are Kubas et al., *J. Chem. Phys.* 2014, 140, 104105
  (`docs/source/electron_transfer.md:273`, `docs/source/quickstart.md:294`).
- Proton-coupled transfer: Cukier, *J. Phys. Chem.* 1996, 100, 15428; Hammes-Schiffer and
  Stuchebrukhov, *Chem. Rev.* 2010, 110, 6939; the proton potential is a Colbert-Miller
  discrete variable representation, Colbert and Miller, *J. Chem. Phys.* 1992, 96, 1982
  (`docs/source/electron_transfer.md:310-315`).
- Zhu-Nakamura rate: as in the molecular-dynamics section.

## The chemistry layer

The record of `crates/mopt-chem` is [CHEMISTRY_LAYER.md](CHEMISTRY_LAYER.md). In summary:

- UFF: A. K. Rappe, C. J. Casewit, K. S. Colwell, W. A. Goddard III, W. M. Skiff,
  *J. Am. Chem. Soc.* 1992, 114, 10024; ported from `src/uff.rs` of mmff-rs 0.2.9
  (GPL-3.0-or-later, the author of mopt-rs), parameters of RDKit (BSD-3-Clause)
  (`crates/mopt-chem/src/uff.rs`).
- Structure edits and the catalog of 182 fragments: ported from `src/editing.rs` of mmff-rs
  0.2.9; rotation fits of Horn, *J. Opt. Soc. Am. A* 1987, 4, 629; Sobol, *USSR Comput. Math.
  Math. Phys.* 1967, 7, 86 (`crates/mopt-chem/src/edit.rs`, `fragments.rs`).
- SMILES: OpenSMILES; Weininger, *J. Chem. Inf. Comput. Sci.* 1988, 28, 31; the parser
  follows chematic-smiles 0.4.29 (MIT) (`crates/mopt-chem/src/smiles.rs`).
- Kekule forms by Edmonds' blossom algorithm (*Can. J. Math.* 1965, 17, 449), following
  chematic-core 0.4.29 (MIT); aromaticity by the Hueckel rule (`crates/mopt-chem/src/perceive.rs`).
- SSSR: Horton, *SIAM J. Comput.* 1987, 16, 358; bridges: Tarjan, *SIAM J. Comput.* 1972, 1, 146
  (`crates/mopt-chem/src/rings.rs`).
- logP: Wildman, Crippen, *J. Chem. Inf. Comput. Sci.* 1999, 39, 868
  (`crates/mopt-chem/src/descriptors.rs`).
- L-BFGS: Liu, Nocedal, *Math. Program.* 1989, 45, 503 (`crates/mopt-chem/src/uff.rs`).

## The viewer and editor (`moledit`)

Implemented from the papers in `crates/mopt-descriptors` (no code of other programs):

- Molden files: Schaftenaar, Noordik, *J. Comput.-Aided Mol. Des.* 2000, 14, 123, and the
  description of the format; fchk files: the keys of Gaussian's formatted checkpoint files
  (`crates/mopt-descriptors/src/wavefunction.rs`).
- Values of spherical Gaussian functions: the real solid harmonics of Helgaker, Jorgensen, Olsen,
  *Molecular Electronic-Structure Theory* (Wiley, 2000), eq. 6.4.47-6.4.50
  (`crates/mopt-descriptors/src/field.rs`).
- Isosurfaces by marching tetrahedra: Doi, Koide, *IEICE Trans.* 1991, E74, 214; the cubes of
  Lorensen, Cline, *Comput. Graph.* 1987, 21(4), 163, without their table
  (`crates/mopt-descriptors/src/isosurface.rs`).
- IGM: Lefebvre et al., *Phys. Chem. Chem. Phys.* 2017, 19, 17928; IGMH: Lu, Chen, *J. Comput.
  Chem.* 2022, 43, 539 (`crates/mopt-descriptors/src/igm.rs`). Free-atom densities of H to Xe:
  mopt-rs's own fits (sums of exponentials, normalized to Z) to spherically averaged
  spin-unrestricted Hartree-Fock densities of the ground states, computed with PySCF (Sun et
  al., *J. Chem. Phys.* 2020, 153, 024109) in the uncontracted ANO-RCC basis (Roos et al., *J.
  Phys. Chem. A* 2004, 108, 2851; 2005, 109, 6575), the open subshells held by the maximum
  overlap method (Gilbert, Besley, Gill, *J. Phys. Chem. A* 2008, 112, 13164) and averaged over
  the directions on a Lebedev grid (Lebedev, Laikov, *Dokl. Math.* 1999, 59, 477); the table and
  the test data are written by `tools/params/fit_free_atom_densities.py`, and no parameters of
  other programs are used. Beyond Xe: free atoms from Slater's rules, Slater, *Phys. Rev.* 1930,
  36, 57.
- Shape: Theodorou, Suter, *Macromolecules* 1985, 18, 1206; surfaces and volumes by the points
  of Shrake, Rupley, *J. Mol. Biol.* 1973, 79, 351 (`crates/mopt-descriptors/src/shape.rs`).
- The one-port groups of the page: the fragments of mmff-rs 0.2.9 placed by its replace
  operation (`crates/mopt-rs/src/cli/moledit_fragments.json`).
- Readers of the files of other programs, written from the published descriptions of the formats
  and the layouts the programs print (no code of cclib, Multiwfn, ASE, pymatgen or another
  program): Cartesian functions of Molden and fchk files (the orders of the Molden description
  and of Gaussian's description of fchk files, gaussian.com/interfacing); wfn (Biegler-Koenig,
  Bader, Tang, *J. Comput. Chem.* 1982, 3, 317) and wfx (the description of AIMAll,
  aim.tkgristmill.com/wfxformat.html; its table of primitive types) in
  `crates/mopt-descriptors/src/aim.rs`; Gaussian and ORCA outputs, ORCA `.hess`, xtb `g98.out`
  and `hessian` (`programs.rs`); VASP POSCAR, CONTCAR, OUTCAR (`vasp.rs`) and CHGCAR, LOCPOT and
  cube files (`volumetric.rs`) after the VASP manual and Gaussian's description of cube files.
  Normal modes of a Hessian with the translations and rotations projected out: Wilson, Decius,
  Cross, *Molecular Vibrations* (McGraw-Hill, 1955). Spectra: Lorentzian and Gaussian lines of
  unit area; NMR shifts `sigma_ref - sigma`, equivalent atoms by the colour refinement of
  `crates/mopt-descriptors/src/graph.rs` (`spectra.rs`).
- The fragments of IGM: the rigid groups (cut at acyclic single bonds between heavy atoms) of
  `crates/mopt-chem/src/groups.rs`; the hiding of the bonding regions above a density cutoff
  (`sign(lambda_2) < 0`), the idea of the plots of NCI and IGM analyses (no code taken), and the
  term of the two atoms of each cut bond left out of `dg_inter` (`Model::without_pairs` of
  `crates/mopt-descriptors/src/igm.rs`), our own construction from the definitions of IGM.

## Reference data and testing only

MultiOptPy 1.21.2 and ASE are used only to produce reference data for tests, through the
scripts in `tools/golden/`; no code from them is included in mopt-rs
(`third_party/README.md:25-29`). The golden data and the comparisons are described in
`docs/source/migration_surfaces.md:8-20` and the files under `tests/golden/`.

## Gaps

The following places name a method without a publication, or cite one incompletely. They are
listed here so that a later change can fill them without changing the entries above.

- Block BFGS/SR1/PSB/FSB/Bofill updates and the RS-I-RFO secular equation: no external
  publication cited (`docs/source/migration_optimizers.md:7-134`).
- L-BFGS, FIRE 2.0, ABC-FIRE, Eve, Prodigy, RAdam/Ranger, and Lookahead: no publication cited;
  the implementations are described as ports of MultiOptPy or are covered by golden tests
  (`docs/source/migration_optimizers.md:147-250`). GPMin is the exception (Garijo del Rio et
  al. 2019).
- Sella's lowest-mode refinement and TS-BFGS: "Hermes et al., J. Chem. Theory Comput." without
  volume, year, or page (`docs/source/migration_optimizers.md:139-143`).
- QSM, ANEB, DNEB, NESB, and the Onsager-Machlup action method: journal, volume, and year only,
  without authors (`docs/source/cli_reference.md:175-187`).
- The Rayleigh-quotient update in the high-index saddle method: *J. Chem. Theory Comput.* 2014,
  133, 1510, without authors (`docs/source/high_index_saddles.md:67`).
- The Müller-Brown surface: named without a citation (`docs/source/calculators.md:11`).
- VPT2/VSCF and the Fermi-resonance test: "Martin et al." without a full reference
  (`docs/source/vibrations.md:170-174`).
- The reaction-path Hamiltonian: Miller, Handy, and Adams named without a full reference
  (`docs/source/vibrations.md:361-367`).
- The ONIOM Wilson-matrix reference: *Chem. Phys.* 2000, 2, 2177, without authors
  (`docs/source/oniom.md:511`).
- `docs/source/kinetics.md` names Sumiya et al. 2015 and Iwata, Oki, Sakaue 2026 inline without
  full details; the full entries are in the reference list of
  `docs/source/kinetics_beyond_tst.md:1334-1337`.
