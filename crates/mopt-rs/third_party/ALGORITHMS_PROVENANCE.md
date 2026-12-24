# Algorithms and their provenance

This file records, area by area, the publication that each implemented method follows and the
file of the repository where that source is recorded. The header of a source file has the exact
equations and choices; the lists of the documentation have the same papers for the reader.

Parameter tables and model Hessians have their own record in
[DISPERSION_AND_PARAMETERS.md](DISPERSION_AND_PARAMETERS.md); the programs whose definitions were
followed for the geodesic interpolation and the direct MaxFlux method are in
[GEODESIC_INTERPOLATE.md](GEODESIC_INTERPOLATE.md) and [PYDMF.md](PYDMF.md).

## Geometry optimization

### Hessian updates and step control

- Updates (`opt::update`): BFGS, Broyden, *J. Inst. Math. Appl.* 1970, 6, 76,
  doi:10.1093/imamat/6.1.76; Fletcher, *Comput. J.* 1970, 13, 317,
  doi:10.1093/comjnl/13.3.317; Goldfarb, *Math. Comput.* 1970, 24, 23,
  doi:10.1090/S0025-5718-1970-0258249-6; Shanno, *Math. Comput.* 1970, 24, 647,
  doi:10.1090/S0025-5718-1970-0274029-X. SR1, Murtagh, Sargent, *Comput. J.* 1970, 13, 185,
  doi:10.1093/comjnl/13.2.185. PSB, Powell, *Nonlinear Programming* 1970, 31,
  doi:10.1016/B978-0-12-597050-1.50006-3. Bofill, *J. Comput. Chem.* 1994, 15, 1,
  doi:10.1002/jcc.540150102. FSB, Farkas, Schlegel, *J. Chem. Phys.* 1999, 111, 10806,
  doi:10.1063/1.480484. TS-BFGS, Anglada, Bofill, *J. Comput. Chem.* 1998, 19, 349; Bungay,
  Poirier, *J. Mol. Struct. (Theochem)* 2002, 591, 35, doi:10.1016/S0166-1280(02)00209-9.
  Flowchart, Birkholz, Schlegel, *Theor. Chem. Acc.* 2016, 135, 84,
  doi:10.1007/s00214-016-1847-3. CFD forms, Zhuang, Siebert, Hase, Kay, Ceotto, *J. Chem.
  Theory Comput.* 2013, 9, 54, doi:10.1021/ct300573h (`opt/update/formulas.rs`). The block
  (multi-secant) forms are described in `docs/source/migration_optimizers.md`.
- Restricted-step RFO (`opt::step::rfo_core`): the papers in the header of the file; Brent's
  root finder, *Comput. J.* 1971, 14, 422, doi:10.1093/comjnl/14.4.422 (`math/roots.rs`).
  Cone-constrained step: Moré, Sorensen, *SIAM J. Sci. Stat. Comput.* 1983, 4, 553,
  doi:10.1137/0904038; Martínez, *SIAM J. Optim.* 1994, 4, 159, doi:10.1137/0804009
  (`opt/step/cone.rs`).
- The refinement of the lowest mode and the TS-BFGS update: Hermes, Sargsyan, Najm, Zádor, as
  given in `docs/source/migration_optimizers.md` and `opt/lowest_mode.rs`.
- L-BFGS: Nocedal, *Math. Comput.* 1980, 35, 773, doi:10.1090/S0025-5718-1980-0572855-7; Liu,
  Nocedal, *Math. Program.* 1989, 45, 503, doi:10.1007/BF01589116 (`opt/step/lbfgs.rs`); the
  damping of the trust-region form: Powell, *Math. Program.* 1978, 14, 224,
  doi:10.1007/BF01588967 (`opt/step/tr_lbfgs.rs`).
- Nonlinear conjugate gradients, FIRE and its variants, and the adaptive first-order methods:
  the papers in the headers of `crates/mopt-rs/src/opt/step/` and in the reference list of
  `docs/source/optimization.md`.
- GPMin follows the published method (Garijo del Rio et al. 2019) and ASE's `GPMin`
  (`docs/source/migration_optimizers.md`).
- The cone-shaped constrained quasi-Newton method (CCQN): Wu, Wang, *J. Chem. Theory Comput.*
  2025, 21, 9054, doi:10.1021/acs.jctc.5c01015 (`opt/step/ccqn.rs`).
- Extended dynamic mode decomposition (`-km`): Williams, Kevrekidis, Rowley, *J. Nonlinear
  Sci.* 2015, 25, 1307, doi:10.1007/s00332-015-9258-5; Schmid, *J. Fluid Mech.* 2010, 656, 5,
  doi:10.1017/S0022112010001217; Tu et al., *J. Comput. Dyn.* 2014, 1, 391,
  doi:10.3934/jcd.2014.1.391 (`analysis/koopman.rs`).
- O1NumHess: Wang, Luo, Wang, Liu, *J. Chem. Theory Comput.* 2025, 21, 10893,
  doi:10.1021/acs.jctc.5c01354 (`pes/o1numhess`).

### Model Hessians

The models selected by `-modelhess` are recorded with their sources in
[DISPERSION_AND_PARAMETERS.md](DISPERSION_AND_PARAMETERS.md), "MultiOptPy's legacy model Hessian
tables" and the surrounding sections. The documentation of the published and legacy variants is
`docs/source/migration_optimizers.md`.

- Lindh's model: Lindh 1995, as described in `docs/source/migration_optimizers.md`.
- Swart's model: M. Swart, F. M. Bickelhaupt, *Int. J. Quantum Chem.* 2006
  (`third_party/DISPERSION_AND_PARAMETERS.md`).
- UFF: A. K. Rappe, C. J. Casewit, K. S. Colwell, W. A. Goddard III, W. M. Skiff,
  *J. Am. Chem. Soc.* 1992, 114, 10024 (`third_party/DISPERSION_AND_PARAMETERS.md`).
- D3: S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* 2010, 132, 154104
  (`third_party/DISPERSION_AND_PARAMETERS.md`).
- D4 and EEQ: E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer, S. Spicher, C. Bannwarth,
  S. Grimme, *J. Chem. Phys.* 2019, 150, 154122; E. Caldeweyher, C. Bannwarth, S. Grimme,
  *J. Chem. Phys.* 2017, 147, 034112 (`third_party/DISPERSION_AND_PARAMETERS.md`).
- The `xtb_*` variants are xtb's models, listed at
  `docs/source/migration_optimizers.md`.

### Coordinates

- Primitive internal coordinates, the linear-bend complements, and the delocalized internal
  coordinates are described in `docs/source/coordinate_systems.md` and
  `docs/source/migration_optimizers.md`.
- The linear-chain schemes are Bakken and Helgaker, *J. Chem. Phys.* 2002, 117, 9160; the
  dihedrals that skip linear atoms are those of geomeTRIC, Wang and Song, *J. Chem. Phys.* 2016,
  144, 214108, doi:10.1063/1.4952956 (`docs/source/coordinate_systems.md`).
- The translation-rotation internal coordinates are Billeter, Turner, Thiel,
  *Phys. Chem. Chem. Phys.* 2000, 2, 2177, doi:10.1039/A909486E (`docs/source/migration_optimizers.md`).
- The variable-cell weight follows Gubler et al. 2023 ("variable cell shape geometry
  optimization", *J. Comput. Phys. X* 2023, 17, 100131;
  `docs/source/migration_optimizers.md`, `docs/source/cli_reference.md`).
- Redundant coordinates and the back-transformation: Pulay, Fogarasi, *J. Chem. Phys.* 1992,
  96, 2856, doi:10.1063/1.462844; Peng, Ayala, Schlegel, Frisch, *J. Comput. Chem.* 1996, 17,
  49, doi:10.1002/(SICI)1096-987X(19960115)17:1<49::AID-JCC5>3.0.CO;2-0 (`coord/system`).
- Superposition: Kabsch, *Acta Crystallogr. A* 1976, 32, 922, doi:10.1107/S0567739476001873;
  1978, 34, 827, doi:10.1107/S0567739478001680 (`coord/alignment.rs`).

## Intrinsic reaction coordinate

- The coordinate itself: Fukui, *J. Phys. Chem.* 1970, 74, 4161, doi:10.1021/j100717a029;
  *Acc. Chem. Res.* 1981, 14, 363, doi:10.1021/ar00072a001.
- Local quadratic approximation: Page, McIver, *J. Chem. Phys.* 1988, 88, 922,
  doi:10.1063/1.454172; Page, Doubleday, McIver, *J. Chem. Phys.* 1990, 93, 5634,
  doi:10.1063/1.459634.
- Hessian-based predictor-corrector: Hratchian, Schlegel, *J. Chem. Phys.* 2004, 120, 9918,
  doi:10.1063/1.1724823; *J. Chem. Theory Comput.* 2005, 1, 61, doi:10.1021/ct0499783.
- Gonzalez-Schlegel steps: *J. Chem. Phys.* 1989, 90, 2154, doi:10.1063/1.456010; *J. Phys.
  Chem.* 1990, 94, 5523, doi:10.1021/j100377a021. Damped velocity Verlet: Hratchian, Schlegel,
  *J. Phys. Chem. A* 2002, 106, 165, doi:10.1021/jp012125b.
- Runge-Kutta steps: Baldridge, Gordon, Steckler, Truhlar, *J. Phys. Chem.* 1989, 93, 5107,
  doi:10.1021/j100350a018 (`irc/rk4.rs`).
- The further methods are listed with their papers in `docs/source/irc.md`.

## Reaction paths and interpolation

- Nudged elastic band (`path/band`): Jónsson, Mills, Jacobsen, in *Classical and Quantum
  Dynamics in Condensed Phase Simulations* 1998, 385, doi:10.1142/9789812839664_0016; climbing
  image, Henkelman, Uberuaga, Jónsson, *J. Chem. Phys.* 2000, 113, 9901,
  doi:10.1063/1.1329672; improved tangent, Henkelman, Jónsson, *J. Chem. Phys.* 2000, 113,
  9978, doi:10.1063/1.1323224.
- Locally updated planes (LUP): Ulitsky, Elber, *J. Chem. Phys.* 1990, 92, 1510,
  doi:10.1063/1.458112; Choi, Elber, *J. Chem. Phys.* 1991, 94, 751, doi:10.1063/1.460343
  (`path/band/lup.rs`).
- Quadratic string method: Burger, Yang, *J. Chem. Phys.* 2006, 124, 054109,
  doi:10.1063/1.2163875 (`docs/source/reaction_paths.md`).
- Adaptive NEB: Maragakis, Andreev, Brumer, Reichman, Kaxiras, *J. Chem. Phys.* 2002, 117,
  4651, doi:10.1063/1.1495401 (`path/band/images.rs`).
- Named in the help of the command as not available: doubly nudged elastic band, Trygubenko,
  Wales, *J. Chem. Phys.* 2004, 120, 2082, doi:10.1063/1.1636455; nudged elastic stiffness
  band, Mitsuta, Asada, *J. Comput. Chem.* 2023, 44, 1884, doi:10.1002/jcc.27169; band after
  the Onsager-Machlup action, Mandelli, Parrinello, *J. Chem. Phys.* 2021, 155, 074103,
  doi:10.1063/5.0059593.
- Growing string method (GSM): Peters et al. 2004 and Zimmerman 2013
  (`docs/source/cli_reference.md`); the full references are in
  `third_party/TWO_STRUCTURE_SEARCHES.md`.
- Freezing string method (FSM): Behn, Zimmerman, Bell, Head-Gordon, *J. Chem. Phys.* 2011, 135,
  224108 (`third_party/TWO_STRUCTURE_SEARCHES.md`, `docs/source/migration_paths.md`).
- Double-sphere AFIR (DS-AFIR): Maeda et al., *J. Comput. Chem.* 2018, 39, 233, eqs. 6-10
  (`docs/source/cli_reference.md`, `docs/source/reaction_paths.md`,
  `third_party/TWO_STRUCTURE_SEARCHES.md`).
- BITSS: Avis, Panter, Kusumaatmaja, *J. Chem. Phys.* 2022, 157, 124107
  (`docs/source/migration_paths.md`).
- Dimer method: Henkelman and Jónsson, *J. Chem. Phys.* 1999, 111, 7010; rotation from the
  Fourier fit and extrapolated gradient after Heyden, Bell, Keil, *J. Chem. Phys.* 2005, 123,
  224101 and Kästner, Sherwood, *J. Chem. Phys.* 2008, 128, 014106; the Lanczos method of `-opt dimer`: Malek,
  Mousseau, *Phys. Rev. E* 2000, 62, 7723
  (`third_party/TWO_STRUCTURE_SEARCHES.md`).
- Improved elastic image pair (iEIP): Liu, Qi, Lei, *J. Chem. Theory Comput.* 2023, 19, 2410;
  the image attraction weights follow DS-AFIR (`third_party/TWO_STRUCTURE_SEARCHES.md`).
- Spring pair method: Cui, Jiang, *Phys. Rev. E* 2024, 110, 064123,
  doi:10.1103/PhysRevE.110.064123 (`path/spring_pair.rs`).
- Anharmonic downward distortion following and the scaled hypersphere search (also between two
  structures): Ohno, Maeda, *Chem. Phys. Lett.* 2004, 384, 277; Maeda, Ohno, *Chem. Phys.
  Lett.* 2005, 404, 95; *J. Phys. Chem. A* 2005, 109, 5742
  (`third_party/TWO_STRUCTURE_SEARCHES.md`).
- Growing Newton trajectory: Quapp, *J. Chem. Phys.* 2005, 122, 174106
  (`third_party/TWO_STRUCTURE_SEARCHES.md`).
- Geodesic interpolation: Zhu, Thompson, Martinez, *J. Chem. Phys.* 2019, 150, 164103, and the
  geodesic-interpolate program ([GEODESIC_INTERPOLATE.md](GEODESIC_INTERPOLATE.md)).
- Direct MaxFlux: Koda and Saito, *J. Chem. Theory Comput.* 2024, 20, 2798; the PyDMF
  definitions are in [PYDMF.md](PYDMF.md).
- Correlated flat-bottom elastic network model: Koda, Saito, *J. Chem. Theory Comput.* 2025,
  21, 3513, doi:10.1021/acs.jctc.4c01549; first form, 2024, 20, 7176,
  doi:10.1021/acs.jctc.4c00792.
- Image-dependent pair potential: Smidstrup, Pedersen, Stokbro, Jónsson, *J. Chem. Phys.*
  2014, 140, 214106, doi:10.1063/1.4878664.
- Bands with a Gaussian process: Koistinen et al., *J. Chem. Phys.* 2017, 147, 152720,
  doi:10.1063/1.4986787; *J. Chem. Theory Comput.* 2019, 15, 6738,
  doi:10.1021/acs.jctc.9b00692; Garrido Torres et al., *Phys. Rev. Lett.* 2019, 122, 156001,
  doi:10.1103/PhysRevLett.122.156001 (`path/band/surrogate.rs`).
- Ridge of a surface: Maronsson, Jónsson, Vegge, *Phys. Chem. Chem. Phys.* 2012, 14, 2884,
  doi:10.1039/C2CP23421A; Ionova, Carter, *J. Chem. Phys.* 1993, 98, 6377,
  doi:10.1063/1.465100 (`path/band/ridge.rs`).
- Barzilai-Borwein steps: *IMA J. Numer. Anal.* 1988, 8, 141, doi:10.1093/imanum/8.1.141.

## High-index saddles

- High-index optimization-based shrinking dimer (HiOSD): J. Yin, L. Zhang, P. Zhang,
  *SIAM J. Sci. Comput.* 2019, 41, A3576 (`docs/source/high_index_saddles.md`).
- Gentlest ascent dynamics for `k = 1`: W. E and X. Zhou, *Nonlinearity* 2011, 24, 1831
  (`docs/source/high_index_saddles.md`).
- The eigenvalue normalization follows M. T. Chu, M. M. Lin, *SIAM J. Numer. Anal.* 2025, 63,
  2343 (`docs/source/high_index_saddles.md`).
- The generalized gentlest ascent dynamics (`ggad`): Quapp, Bofill, *Theor. Chem. Acc.* 2014,
  133, 1510, doi:10.1007/s00214-014-1510-9 (`docs/source/high_index_saddles.md`).
- The iHiSD flow: Su, Wang, Zhang, Zhao, Zheng, *SIAM J. Numer. Anal.* 2025, 63, 1757,
  doi:10.1137/25M173212X (`path/hisd/settings.rs`).
- The locally optimal block preconditioned conjugate gradients of the directions: Knyazev,
  *SIAM J. Sci. Comput.* 2001, 23, 517, doi:10.1137/S1064827500366124.
- Inertia additivity: E. V. Haynsworth, *Linear Algebra Appl.* 1968, 1, 73
  (`docs/source/high_index_saddles.md`).
- Oja's flow of the subspace: Oja, *J. Math. Biol.* 1982, 15, 267, doi:10.1007/BF00275687
  (`path/hisd/modes.rs`).

## Exploration, networks, and conformer search

- Artificial force induced reaction: Maeda, Morokuma, *J. Chem. Phys.* 2010, 132, 241102,
  doi:10.1063/1.3457903; *J. Chem. Theory Comput.* 2011, 7, 2335, doi:10.1021/ct200290m;
  Maeda, Taketsugu, Morokuma, *J. Comput. Chem.* 2014, 35, 166, doi:10.1002/jcc.23481. For
  periodic systems: Takagi et al., *Phys. Rev. B* 2017, 95, 184110,
  doi:10.1103/PhysRevB.95.184110; for molecular crystals: Kondo, Hasegawa, Maeda, *Bull. Chem.
  Soc. Jpn.* 2026, 99, uoag012, doi:10.1093/bulcsj/uoag012 (`docs/source/mapper_design.md`).
- The Avoiding model function for a minimum-energy conical intersection: Maeda, Ohno, Morokuma,
  *Adv. Phys. Chem.* 2012, 268124 (`docs/source/mapper_design.md`).
- Goal-directed search with RRT and SC-AFIR: Nakao, Harabuchi, Maeda, Tsuda,
  *Phys. Chem. Chem. Phys.* 2022, 24, 10305, doi:10.1039/D2CP01079H
  (`docs/source/mapper_design.md`).
- Missing-connection search: Carr, Trygubenko, Wales, *J. Chem. Phys.* 2005, 122, 234903,
  arXiv:cond-mat/0504785 (`docs/source/mapper_design.md`).
- Graph-based exploration with CREST: Pracht, Bohle, Grimme,
  *Phys. Chem. Chem. Phys.* 2020, 22, 7169 (`docs/source/searches.md`,
  `docs/source/mapper_design.md`).
- Conformer comparison and rotamer tests: CREGEN as above; the conformer generation and
  comparison also follow Grimme, *J. Chem. Theory Comput.* 2019, 15, 2847; Pracht, Bohle,
  Grimme, *Phys. Chem. Chem. Phys.* 2020, 22, 7169; Pracht et al.,
  *J. Chem. Phys.* 2024, 160, 114110 (`docs/source/searches.md`).
- Conformer search: internal-coordinate Monte Carlo, Chang, Guida, Still, *J. Am. Chem. Soc.*
  1989, 111, 4379, doi:10.1021/ja00194a035; stochastic kicks, Saunders, *J. Am. Chem. Soc.*
  1987, 109, 3150, doi:10.1021/ja00244a051; low-mode search, Kolossváry, Guida, *J. Am. Chem.
  Soc.* 1996, 118, 5011, doi:10.1021/ja952478m (`workflow/confsearch`).
- Graph-based dihedral driving and the SD/energy-lowering path following in
  `docs/source/mapper.md` cite Ohno and Maeda, *Chem. Phys. Lett.* 2004, 384, 277 (ADDF).
- The nanoreactor potential: Wang et al., *Nat. Chem.* 2014, 6, 1044
  (`docs/source/mapper.md`, `docs/source/migration_surfaces.md`).
- Refinement of the reactive events of a nanoreactor trajectory: Wang, McGibbon, Pande,
  Martinez, *J. Chem. Theory Comput.* 2016, 12, 638, doi:10.1021/acs.jctc.5b00830
  (`workflow/mapper/nanoreactor.rs`).
- Shortest paths: Dijkstra, *Numer. Math.* 1959, 1, 269, doi:10.1007/BF01386390.
- Virtual ligands (`biasopt`): Matsuoka, Harabuchi, Maeda, *ACS Catal.* 2022, 12, 3752,
  doi:10.1021/acscatal.2c00267; Matsuoka et al., *Org. Biomol. Chem.* 2023, 21, 3132,
  doi:10.1039/D3OB00398A; *ACS Catal.* 2024, 14, 16297, doi:10.1021/acscatal.4c06003; *J.
  Chem. Inf. Model.* 2025, 65, 6913, doi:10.1021/acs.jcim.5c00815
  (`docs/source/bias_optimization.md`).
- One-electron atoms in place of the substituents of a ligand, fitted to its frontier orbital
  (`workflow/model_ligand/`, `pes/native/gxtb/caps.rs`): the idea of the frontier-orbital-consistent
  quantum-capping potentials of Ohnishi, Nakao, Sato, Sakaki, *J. Phys. Chem. A* 2008, 112, 1946,
  doi:10.1021/jp710310s, in the terms of g-xTB.
- Analyses of the network in the report (maps, layout, energetic span, clusters, path theory):
  the list at the end of `docs/source/mapper.md`.

## Bias potentials and combined surfaces

- Seam model function: Maeda, Ohno, Morokuma, *J. Phys. Chem. A* 2009, 113, 1704,
  doi:10.1021/jp810898u (`pes/combine/functions.rs`).
- Penalty function: Levine, Coe, Martínez, *J. Phys. Chem. B* 2008, 112, 405,
  doi:10.1021/jp0761618. Gradient projection: Bearpark, Robb, Schlegel, *Chem. Phys. Lett.*
  1994, 223, 269, doi:10.1016/0009-2614(94)00433-1; update of the branching plane: Maeda,
  Ohno, Morokuma, *J. Chem. Theory Comput.* 2010, 6, 1538, doi:10.1021/ct1000268
  (`pes/combine/projection.rs`).
- Related earlier work to the steps within the seam (null space of the branching plane and of the
  constraints; written for mopt-rs, no equations or code taken from these): Anglada, Bofill, *J.
  Comput. Chem.* 1997, 18, 992,
  doi:10.1002/(sici)1096-987x(199706)18:8<992::aid-jcc3>3.0.co;2-l; Sicilia, Blancafort,
  Bearpark, Robb, *J. Chem. Theory Comput.* 2008, 4, 257, doi:10.1021/ct7002435; De Vico,
  Olivucci, Lindh, *J. Chem. Theory Comput.* 2005, 1, 1029, doi:10.1021/ct0500949.
- Energy shift of a state: Hatanaka, Morokuma, *J. Chem. Theory Comput.* 2014, 10, 4184,
  doi:10.1021/ct500668n (`pes/term.rs`).
- Constant pulling force: Ribas-Arino, Shiga, Marx, *Angew. Chem. Int. Ed.* 2009, 48, 4190,
  doi:10.1002/anie.200900673 (`pes/bias/artificial_force.rs`, `restraints.rs`).
- Metadynamics: Laio, Parrinello, *Proc. Natl. Acad. Sci. U.S.A.* 2002, 99, 12562,
  doi:10.1073/pnas.202427399 (`pes/bias/metadynamics.rs`); on the RMSD: Grimme, *J. Chem.
  Theory Comput.* 2019, 15, 2847, doi:10.1021/acs.jctc.9b00143
  (`pes/bias/rmsd_metadynamics.rs`).
- Cone repulsion (`-cp`): Matsuoka, Harabuchi, Maeda, *ACS Catal.* 2022, 12, 3752,
  doi:10.1021/acscatal.2c00267. The radii of the ellipsoids (`-aerp`): Luo, Goddard, *J. Chem.
  Theory Comput.* 2025, 21, 499, doi:10.1021/acs.jctc.4c01435 (`parameters/forcefield.rs`).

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
  (`docs/source/molecular_dynamics.md`).
- Path collective variables: Branduardi, Gervasio, Parrinello, *J. Chem. Phys.* 2007, 126,
  054103 (`docs/source/molecular_dynamics.md`).
- Wigner sampling of the initial conditions: Hillery, O'Connell, Scully, Wigner, *Phys. Rep.*
  1984, 106, 121, doi:10.1016/0370-1573(84)90160-1 (`docs/source/molecular_dynamics.md`).
- Surface hopping by Zhu-Nakamura theory: Zhu and Nakamura, *J. Chem. Phys.* 1994, 101, 10630;
  Zhu, Kamisaka, Nakamura, *J. Chem. Phys.* 2001, 115, 11036; Ishida, Nanbu, Nakamura,
  *Int. Rev. Phys. Chem.* 2017, 36, 229; the diabatic forces are those of Yu, Xu, Lei, Zhu, Wen,
  *Phys. Chem. Chem. Phys.* 2014, 16, 25883 (`docs/source/molecular_dynamics.md`).
- Quantum correction factor: Ramírez, López-Ciudad, Kumar, Marx, *J. Chem. Phys.* 2004, 121, 3973,
  doi:10.1063/1.1774986
  (`docs/source/molecular_dynamics.md`).
- Thermal conductivity and Green-Kubo: Evans, *Phys. Rev. A* 1986, 34, 1449; Fan et al.,
  *Phys. Rev. B* 2015, 92, 094301; Müller-Plathe, *J. Chem. Phys.* 1997, 106, 6082
  (`docs/source/molecular_dynamics.md`).
- Block-average errors: Flyvbjerg and Petersen, *J. Chem. Phys.* 1989, 91, 461; Lee et al.,
  *Phys. Rev. E* 2011, 83, 066706 (`docs/source/molecular_dynamics.md`).
- Fast Fourier transform of the velocity autocorrelation: Kneller et al.,
  *Comput. Phys. Commun.* 1995, 91, 191 (`docs/source/molecular_dynamics.md`).
- Finite-size correction of diffusion: Yeh and Hummer, *J. Phys. Chem. B* 2004, 108, 15873
  (`docs/source/molecular_dynamics.md`).
- One Nosé-Hoover thermostat: Nosé, *J. Chem. Phys.* 1984, 81, 511, doi:10.1063/1.447334;
  Hoover, *Phys. Rev. A* 1985, 31, 1695, doi:10.1103/PhysRevA.31.1695; the weights of order 3
  and 5: Suzuki, *J. Math. Phys.* 1991, 32, 400, doi:10.1063/1.529425; Yoshida, *Phys. Lett.
  A* 1990, 150, 262, doi:10.1016/0375-9601(90)90092-3.
- Langevin dynamics with velocity Verlet: Bussi, Parrinello, *Phys. Rev. E* 2007, 75, 056707,
  doi:10.1103/PhysRevE.75.056707.
- Anisotropic stochastic cell rescaling: Del Tatto, Raiteri, Bernetti, Bussi, *Appl. Sci.*
  2022, 12, 1139, doi:10.3390/app12031139.
- SHAKE and RATTLE: Ryckaert, Ciccotti, Berendsen, *J. Comput. Phys.* 1977, 23, 327,
  doi:10.1016/0021-9991(77)90098-5; Andersen, *J. Comput. Phys.* 1983, 52, 24,
  doi:10.1016/0021-9991(83)90014-1.
- Umbrella sampling: Torrie, Valleau, *J. Comput. Phys.* 1977, 23, 187,
  doi:10.1016/0021-9991(77)90121-8; WHAM: Kumar et al., *J. Comput. Chem.* 1992, 13, 1011,
  doi:10.1002/jcc.540130812; MBAR: Shirts, Chodera, *J. Chem. Phys.* 2008, 129, 124105,
  doi:10.1063/1.2978177.
- Coordination number as a variable: Iannuzzi, Laio, Parrinello, *Phys. Rev. Lett.* 2003, 90,
  238302, doi:10.1103/PhysRevLett.90.238302.
- Green-Kubo relations: Green, *J. Chem. Phys.* 1954, 22, 398, doi:10.1063/1.1740082; Kubo,
  *J. Phys. Soc. Jpn.* 1957, 12, 570, doi:10.1143/JPSJ.12.570.

## Vibrations and thermochemistry

- Low frequencies in the entropy: Grimme, *Chem. Eur. J.* 2012, 18, 9955,
  doi:10.1002/chem.201200497 (interpolation to a rotor); Ribeiro, Marenich, Cramer, Truhlar,
  *J. Phys. Chem. B* 2011, 115, 14556, doi:10.1021/jp205508z (raised frequencies); in the
  thermal energy: Li, Gomes, Mallikarjun Sharada, Bell, Head-Gordon, *J. Phys. Chem. C* 2015,
  119, 1840, doi:10.1021/jp509921r; the inversion of small imaginary frequencies as in
  GoodVibes: Luchini, Alegre-Requena, Funes-Ardoiz, Paton, *F1000Research* 2020, 9, 291,
  doi:10.12688/f1000research.22758.1 (`vib/thermo.rs`).
- Vibrational perturbation theory: Nielsen, *Rev. Mod. Phys.* 1951, 23, 90,
  doi:10.1103/RevModPhys.23.90; Mills, in *Molecular Spectroscopy: Modern Research* 1972, 115,
  doi:10.1016/B978-0-12-580640-4.50013-3; test of the Fermi resonances: Martin, Lee, Taylor,
  François, *J. Chem. Phys.* 1995, 103, 2589, doi:10.1063/1.469681 (`vib/vpt2.rs`).
- Vibrational self-consistent field: Bowman, *J. Chem. Phys.* 1978, 68, 608,
  doi:10.1063/1.435782; Gerber, Ratner, *Chem. Phys. Lett.* 1979, 68, 195,
  doi:10.1016/0009-2614(79)80099-8 (`vib/vscf.rs`).
- Reaction-path Hamiltonian: Miller, Handy, Adams, *J. Chem. Phys.* 1980, 72, 99,
  doi:10.1063/1.438959 (`vib/path.rs`).
- Small-curvature tunnelling: Lu et al., *Comput. Phys. Commun.* 1992, 71, 235 and Liu et al.,
  *J. Am. Chem. Soc.* 1993, 115, 2408 (`docs/source/vibrations.md`,
  `docs/source/kinetics.md`).
- Natural reaction orbitals: Ebisawa et al., *Phys. Chem. Chem. Phys.* 2022, 24, 3532
  (`docs/source/vibrations.md`, `docs/source/cli_reference.md`).
- Unified reaction valley approach: Zou, Sexton, Kraka, Freindorf, Cremer, *J. Chem. Theory
  Comput.* 2016, 12, 650, doi:10.1021/acs.jctc.5b01098. Local modes: Konkoli, Cremer, *Int. J.
  Quantum Chem.* 1998, 67, 1; Zou, Kalescky, Kraka, Cremer, *J. Chem. Phys.* 2012, 137,
  084114, doi:10.1063/1.4747339 (`vib/local.rs`). Compliance constants: Decius, *J. Chem.
  Phys.* 1963, 38, 241, doi:10.1063/1.1733469.
- Partial Hessians: Head, *Int. J. Quantum Chem.* 1997, 65, 827; Li, Jensen, *Theor. Chem.
  Acc.* 2002, 107, 211, doi:10.1007/s00214-001-0317-7 (`vib/partial.rs`). Phonons of a
  supercell: Parlinski, Li, Kawazoe, *Phys. Rev. Lett.* 1997, 78, 4063,
  doi:10.1103/PhysRevLett.78.4063 (`vib/phonon.rs`).
- Reactive orbital energy theory: Tsuneda, Singh, *J. Comput. Chem.* 2014, 35, 1093,
  doi:10.1002/jcc.23599; Tsuneda, Singh, Chattaraj, *Phys. Chem. Chem. Phys.* 2018, 20, 14211,
  doi:10.1039/C8CP00461G (`analysis/orbitals/roet.rs`).

## Kinetics

- Transition-state theory: Eyring, *J. Chem. Phys.* 1935, 3, 107; Wigner,
  *Trans. Faraday Soc.* 1938, 34, 29 (`docs/source/kinetics_beyond_tst.md`).
- Wigner tunnelling correction: Wigner, *Z. Phys. Chem. B* 1932, 19, 203
  (`docs/source/kinetics_beyond_tst.md`).
- Eckart and Skodje-Truhlar barriers: Eckart, *Phys. Rev.* 1930, 35, 1303; Johnston and
  Heicklen, *J. Phys. Chem.* 1962, 66, 532; Skodje and Truhlar, *J. Phys. Chem.* 1981, 85, 624
  (`docs/source/kinetics_beyond_tst.md`).
- Bell's tunnelling: Bell, *Trans. Faraday Soc.* 1959, 55, 1, and *The Tunnel Effect in
  Chemistry*, 1980 (`docs/source/kinetics.md`).
- Kramers: Kramers, *Physica* 1940, 7, 284; Hänggi, Talkner, Borkovec, *Rev. Mod. Phys.* 1990,
  62, 251 (`docs/source/kinetics.md`).
- Grote-Hynes: Grote and Hynes, *J. Chem. Phys.* 1980, 73, 2715
  (`docs/source/kinetics.md`).
- Landau-Zener probability: Landau, *Phys. Z. Sowjetunion* 1932, 2, 46; Zener, *Proc. R. Soc.
  Lond. A* 1932, 137, 696, doi:10.1098/rspa.1932.0165. Weak coupling (Airy form): Delos, *J.
  Chem. Phys.* 1973, 59, 2365, doi:10.1063/1.1680345, as given by Harvey, *Phys. Chem. Chem.
  Phys.* 2007, 9, 331, and Lykhin et al., *Int. J. Quantum Chem.* 2016, 116, 750
  (`docs/source/kinetics.md`).
- Canonical variational theory: Garrett, Truhlar, *J. Chem. Phys.* 1979, 70, 1593,
  doi:10.1063/1.437698 (`kinetics/rate/variational.rs`).
- Marcus theory: Marcus, *J. Chem. Phys.* 1956, 24, 966; Marcus and Sutin, *Biochim. Biophys.
  Acta* 1985, 811, 265 (`docs/source/kinetics_beyond_tst.md`).
- Marcus-Levich-Jortner: Jortner, *J. Chem. Phys.* 1976, 64, 4860; Ulstrup and Jortner,
  *J. Chem. Phys.* 1975, 63, 4358 (`docs/source/electron_transfer.md`).
- Zhu-Nakamura: as in the molecular-dynamics section above (`docs/source/kinetics.md`).
- RRKM: Marcus, *J. Chem. Phys.* 1952, 20, 359; Beyer and Swinehart, *Commun. ACM* 1973, 16,
  379; Stein and Rabinovitch, *J. Chem. Phys.* 1973, 58, 2438; Miller,
  *J. Am. Chem. Soc.* 1979, 101, 6810 (`docs/source/kinetics_beyond_tst.md`).
- Troe's fall-off: Troe, *J. Chem. Phys.* 1977, 66, 4745; Pilling and Robertson,
  *Annu. Rev. Phys. Chem.* 2003, 54, 245; Allen, Goldsmith, Green,
  *Phys. Chem. Chem. Phys.* 2012, 14, 1131 (`docs/source/kinetics_beyond_tst.md`).
- Master equation and stochastic simulation: Gillespie, *J. Comput. Phys.* 1976, 22, 403 and
  *J. Phys. Chem.* 1977, 81, 2340; Bortz, Kalos, Lebowitz, *J. Comput. Phys.* 1975, 17, 10
  (`docs/source/kinetics_beyond_tst.md`).
- ROS2 integration: Verwer, Spee, Blom, Hundsdorfer, *SIAM J. Sci. Comput.* 1999, 20, 1456
  (`docs/source/kinetics.md`).
- Rate constant matrix contraction (RCMC): Sumiya, Nagahata, Komatsuzaki, Taketsugu, Maeda,
  *J. Phys. Chem. A* 2015, 119, 11641, doi:10.1021/acs.jpca.5b09447; Iwata, Oki, Sakaue,
  *SIAM J. Sci. Comput.* 2026, 48, A261, doi:10.1137/24M1668639 (`docs/source/kinetics_beyond_tst.md`).
- Markov state models: Prinz et al., *J. Chem. Phys.* 2011, 134, 174105
  (`docs/source/kinetics.md`).
- Branching and autoxidation: Lee and Goodman, *J. Am. Chem. Soc.* 2020, 142, 9210;
  *Org. Biomol. Chem.* 2021, 19, 3940 (`docs/source/kinetics_beyond_tst.md`).
- Diffusion limit: Smoluchowski, *Z. Phys. Chem.* 1918, 92, 129, doi:10.1515/zpch-1918-9209;
  Collins, Kimball, *J. Colloid Sci.* 1949, 4, 425 (`kinetics/rate/diffusion.rs`).
- Free volume of a solvent: Mammen, Shakhnovich, Deutch, Whitesides, *J. Org. Chem.* 1998, 63,
  3821, doi:10.1021/jo970944f, in the form of GoodVibes (`kinetics/species.rs`).
- Exponential of a generator: uniformization, Jensen, *Scand. Actuar. J.* 1953, 87,
  doi:10.1080/03461238.1953.10419459; Grassmann, *Comput. Oper. Res.* 1977, 4, 47,
  doi:10.1016/0305-0548(77)90007-7; integrals, Van Loan, *IEEE Trans. Autom. Control* 1978,
  23, 395, doi:10.1109/TAC.1978.1101743 (`kinetics/expm.rs`).
- Explicit integration: Dormand, Prince, *J. Comput. Appl. Math.* 1980, 6, 19,
  doi:10.1016/0771-050X(80)90013-3; gamma deviates: Marsaglia, Tsang, *ACM Trans. Math.
  Softw.* 2000, 26, 363, doi:10.1145/358407.358414.
- Energy-grained master equations, eliminations, sensitivities, and the other parts beyond
  transition-state theory: the numbered list of `docs/source/kinetics_beyond_tst.md`, section
  8.

## Native potentials and electronic structure

Parameter provenance is in [DISPERSION_AND_PARAMETERS.md](DISPERSION_AND_PARAMETERS.md); the
method sources are:

- Lennard-Jones: Jones, *Proc. R. Soc. Lond. A* 1924, 106, 463, doi:10.1098/rspa.1924.0082, with
  the UFF parameters of Rappe et al., *J. Am. Chem. Soc.* 1992, 114,
  10024 (`third_party/DISPERSION_AND_PARAMETERS.md`).
- Effective medium theory: Jacobsen, Stoltze, Nørskov, *Surf. Sci.* 1996, 366, 394, as
  tabulated in ASE (`third_party/DISPERSION_AND_PARAMETERS.md`).
- Embedded-atom method: Daw and Baskes, *Phys. Rev. B* 1984, 29, 6443; the functions and
  parameters of Zhou, Johnson, Wadley, *Phys. Rev. B* 2004, 69, 144113
  (`third_party/DISPERSION_AND_PARAMETERS.md`,
  `docs/source/migration_surfaces.md`).
- Modified embedded-atom method: Baskes, *Phys. Rev. B* 1992, 46, 2727, with the screening of
  Baskes, Angelo, Bisson, *Modell. Simul. Mater. Sci. Eng.* 1994, 2, 505, and the equation of
  state of Rose, Smith, Guinea, Ferrante, *Phys. Rev. B* 1984, 29, 2963 (`third_party/DISPERSION_AND_PARAMETERS.md`,
  `docs/source/migration_surfaces.md`).
- Tersoff: Tersoff, *Phys. Rev. B* 1988, 37, 6991; 1988, 38, 9902 and 1989, 39, 5566
  (`third_party/DISPERSION_AND_PARAMETERS.md`,
  `docs/source/migration_surfaces.md`).
- GFN0-xTB: Pracht, Caldeweyher, Ehlert, Grimme, ChemRxiv 2019,
  DOI 10.26434/chemrxiv.8326202.v1, following gfn0-rs
  (`third_party/DISPERSION_AND_PARAMETERS.md`).
- GFN1-xTB: Grimme, Bannwarth, Shushkov, *J. Chem. Theory Comput.* 2017, 13, 1989
  (`third_party/DISPERSION_AND_PARAMETERS.md`).
- GFN2-xTB: Bannwarth, Ehlert, Grimme, *J. Chem. Theory Comput.* 2019, 15, 1652,
  doi:10.1021/acs.jctc.8b01176 (`pes/native/gfn2`).
- GFN-FF: Spicher and Grimme, *Angew. Chem. Int. Ed.* 2020, 59, 15665,
  DOI 10.1002/anie.202004239 (`third_party/DISPERSION_AND_PARAMETERS.md`).
- g-xTB 2.0.1: Froitzheim, Müller, Hansen, Grimme, ChemRxiv 2025,
  doi:10.26434/chemrxiv-2025-bjxvt ([GXTB.md](GXTB.md)); its basis q-vSZP: Müller, Hansen,
  Grimme, *J. Chem. Phys.* 2023, 159, 164108, doi:10.1063/5.0172373; its charges EEQ-BC:
  Froitzheim, Müller, Hansen, Grimme, *J. Chem. Phys.* 2025, 162, 214109,
  doi:10.1063/5.0268978; integrals: Obara, Saika, *J. Chem. Phys.* 1986, 84, 3963,
  doi:10.1063/1.450106.
- Simplified Tamm-Dancoff approximation for the excited states of GFN0-xTB: Grimme,
  *J. Chem. Phys.* 2013, 138, 244104 (`third_party/DISPERSION_AND_PARAMETERS.md`).
- Stability of a solution (`-calc_opt` of g-xTB): Seeger, Pople, *J. Chem. Phys.* 1977, 66,
  3045; Fukutome, *Int. J. Quantum Chem.* 1981, 20, 955; the eigensolver: Davidson, *J.
  Comput. Phys.* 1975, 17, 87, doi:10.1016/0021-9991(75)90065-0
  (`docs/source/calculators.md`).
- Dispersion: D3, Grimme, Antony, Ehrlich, Krieg, *J. Chem. Phys.* 2010, 132, 154104,
  doi:10.1063/1.3382344; damping, Grimme, Ehrlich, Goerigk, *J. Comput. Chem.* 2011, 32, 1456,
  doi:10.1002/jcc.21759; D4, Caldeweyher et al., *J. Chem. Phys.* 2019, 150, 154122,
  doi:10.1063/1.5090222; three-body term, Axilrod, Teller, *J. Chem. Phys.* 1943, 11, 299,
  doi:10.1063/1.1723844 (`pes/dispersion`; the parameters in
  `third_party/DISPERSION_AND_PARAMETERS.md`).
- Müller-Brown surface: *Theor. Chim. Acta* 1979, 53, 75, doi:10.1007/BF00547608
  (`pes/native/muller_brown.rs`).
- Convergence of the density: modified Broyden mixing, Johnson, *Phys. Rev. B* 1988, 38,
  12807, doi:10.1103/PhysRevB.38.12807; CDIIS, Pulay, *Chem. Phys. Lett.* 1980, 73, 393,
  doi:10.1016/0009-2614(80)80396-4, and *J. Comput. Chem.* 1982, 3, 556,
  doi:10.1002/jcc.540030413; ADIIS, Hu, Yang, *J. Chem. Phys.* 2010, 132, 054109,
  doi:10.1063/1.3304922; trust-region augmented Hessian, Helmich-Paris, *J. Chem. Phys.* 2021,
  154, 164104, doi:10.1063/5.0040798; truncated conjugate gradients, Steihaug, *SIAM J. Numer.
  Anal.* 1983, 20, 626, doi:10.1137/0720042. Electronic temperature: Mermin, *Phys. Rev.*
  1965, 137, A1441, doi:10.1103/PhysRev.137.A1441.
- Gaussian expansions of Slater functions: Stewart, *J. Chem. Phys.* 1970, 52, 431,
  doi:10.1063/1.1672702. Ewald summation: *Ann. Phys.* 1921, 369, 253,
  doi:10.1002/andp.19213690304.
- Tamm-Dancoff states of GFN0-xTB and GFN1-xTB and their gradients: Niehaus et al., *Phys.
  Rev. B* 2001, 63, 085108, doi:10.1103/PhysRevB.63.085108; Heringer, Niehaus, Wanko,
  Frauenheim, *J. Comput. Chem.* 2007, 28, 2589, doi:10.1002/jcc.20697; Furche, Ahlrichs, *J.
  Chem. Phys.* 2002, 117, 7433, doi:10.1063/1.1508368.
- Diabatic states: block diagonalization, Pacher, Cederbaum, Köppel, *J. Chem. Phys.* 1988,
  89, 7367, doi:10.1063/1.455268; along a path, Neville, Seidu, Schuurman, *J. Chem. Phys.*
  2020, 152, 114110, doi:10.1063/1.5143126 (`analysis/diabatic.rs`).

## ONIOM

- The subtraction scheme: Svensson, Humbel, Froese, Matsubara, Sieber, Morokuma, *J. Phys.
  Chem.* 1996, 100, 19357, doi:10.1021/jp962071j; link atoms and gradients: Dapprich,
  Komáromi, Byun, Morokuma, Frisch, *J. Mol. Struct. THEOCHEM* 1999, 461-462, 1,
  doi:10.1016/S0166-1280(98)00475-8 (`docs/source/oniom.md`).
- Electronic embedding: Vreven et al., *J. Chem. Theory Comput.* 2006, 2, 815
  (`docs/source/oniom.md`).
- Redistributed charge scheme: Lin and Truhlar, *J. Phys. Chem. A* 2005, 109, 3991,
  doi:10.1021/jp0446332
  (`docs/source/oniom.md`).
- Relaxed model system before every evaluation: Vreven et al., *J. Comput. Chem.* 2003, 24, 760
  (`docs/source/oniom.md`).
- Microiterations in delocalized coordinates of the fragments: Billeter, Turner, Thiel, *Phys.
  Chem. Chem. Phys.* 2000, 2, 2177, doi:10.1039/A909486E (`docs/source/oniom.md`).
- The preconditioned inverse iteration: Knyazev, *SIAM J. Sci. Comput.* 2001, 23, 517
  (`docs/source/oniom.md`).
- Relaxation of the environment (`pes/microiter`): truncated Newton, Dembo, Eisenstat,
  Steihaug, *SIAM J. Numer. Anal.* 1982, 19, 400, doi:10.1137/0719025; Nash, *J. Comput. Appl.
  Math.* 2000, 124, 45, doi:10.1016/S0377-0427(00)00426-X; preconditioner, Packwood et al.,
  *J. Chem. Phys.* 2016, 144, 164109, doi:10.1063/1.4947024; line search on the gradient
  alone, Wilke, Kok, Snyman, Groenwold, *Optim. Eng.* 2013, 14, 275,
  doi:10.1007/s11081-011-9178-7; Broyden, *Math. Comput.* 1965, 19, 577,
  doi:10.1090/S0025-5718-1965-0198670-6; Polyak, Boulanger, Sen, Thiel, *Phys. Chem. Chem.
  Phys.* 2013, 15, 14188, doi:10.1039/C3CP51669E.

## Electron transfer

- EDEEL: Mutsuji, Saita, Maeda, *RSC Adv.* 2023, 13, 32097, and chapter 3 of Mutsuji's PhD
  thesis (`docs/source/electron_transfer.md`).
- Between two separate molecules (`kinetics/rate/outer_sphere.rs`,
  `workflow/electron_transfer_pair.rs`): the work of the reactants, the outer sphere and the
  precursor complex of Marcus and Sutin, *Biochim. Biophys. Acta* 1985, 811, 265,
  doi:10.1016/0304-4173(85)90014-X, and Sutin, *Prog. Inorg. Chem.* 1983, 30, 441,
  doi:10.1002/9780470166314.ch9.
- GMH coupling: Cave and Newton, *Chem. Phys. Lett.* 1996, 249, 15
  (`docs/source/electron_transfer.md`).
- Projection methods for transfer integrals: Valeev, Coropceanu, da Silva Filho, Salman,
  Brédas, *J. Am. Chem. Soc.* 2006, 128, 9882, doi:10.1021/ja061827h; Baumeier, Kirkpatrick,
  Andrienko, *Phys. Chem. Chem. Phys.* 2010, 12, 11103 (`docs/source/electron_transfer.md`).
  Differences of charges between fragments: Voityuk, Rösch, *J. Chem. Phys.* 2002, 117, 5607,
  doi:10.1063/1.1502255.
- Marcus rate and the four-point reorganization energy: Marcus and Marcus-Sutin as above, and
  Nelsen, Blackstock, Kim, *J. Am. Chem. Soc.* 1987, 109, 677, doi:10.1021/ja00237a007; the HAB11 benchmark structures are Kubas et al., *J. Chem. Phys.* 2014, 140, 104105
  (`docs/source/electron_transfer.md`, `docs/source/quickstart.md`).
- Proton-coupled transfer: Cukier, *J. Phys. Chem.* 1996, 100, 15428; Hammes-Schiffer and
  Stuchebrukhov, *Chem. Rev.* 2010, 110, 6939; the proton potential is a Colbert-Miller
  discrete variable representation, Colbert and Miller, *J. Chem. Phys.* 1992, 96, 1982
  (`docs/source/electron_transfer.md`).
- Zhu-Nakamura rate: as in the molecular-dynamics section.
- Nuclear tunnelling factor: Scher, Holstein, *Philos. Mag. B* 1981, 44, 343,
  doi:10.1080/01418638108223557 (`kinetics/rate/inner_sphere.rs`). Couplings from spectra:
  Mulliken, *J. Am. Chem. Soc.* 1952, 74, 811, doi:10.1021/ja01123a067; Hush, *Prog. Inorg.
  Chem.* 1967, 8, 391, doi:10.1002/9780470166093.ch7. Distance of a charge transfer: Le
  Bahers, Adamo, Ciofini, *J. Chem. Theory Comput.* 2011, 7, 2498, doi:10.1021/ct200308m.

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
  (`sign(lambda_2) < 0`), the idea of the plots of NCI (Johnson et al., *J. Am. Chem. Soc.* 2010, 132, 6498,
  doi:10.1021/ja100936w) and IGM analyses (no code taken), and the
  term of the two atoms of each cut bond left out of `dg_inter` (`Model::without_pairs` of
  `crates/mopt-descriptors/src/igm.rs`), our own construction from the definitions of IGM.

## Molecular and electronic descriptors

Every descriptor of `crates/mopt-descriptors` has its paper and DOI in its entry of the registry;
`docs/source/descriptor_catalogue.md` and `docs/source/descriptors.md` list them.

## Numerical methods

- Hyper-dual numbers: Fike, Alonso, AIAA paper 2011-886, doi:10.2514/6.2011-886
  (`math/ad/hyperdual.rs`).
- Fast Fourier transform: Cooley, Tukey, *Math. Comput.* 1965, 19, 297,
  doi:10.1090/S0025-5718-1965-0178586-1 (`math/fft.rs`).
- Random numbers: Steele, Lea, Flood, *ACM SIGPLAN Not.* 2014, 49, 453,
  doi:10.1145/2714064.2660195; Blackman, Vigna, *ACM Trans. Math. Softw.* 2021, 47,
  doi:10.1145/3460772; Box, Muller, *Ann. Math. Stat.* 1958, 29, 610,
  doi:10.1214/aoms/1177706645; rotations, Shoemake, *Graphics Gems III* 1992, 124,
  doi:10.1016/B978-0-08-050755-2.50036-1 (`core_infra/rng.rs`).
- Multidimensional scaling and principal components: Torgerson, *Psychometrika* 1952, 17, 401,
  doi:10.1007/BF02288916; Gower, *Biometrika* 1966, 53, 325, doi:10.1093/biomet/53.3-4.325;
  Pearson, *Philos. Mag.* 1901, 2, 559, doi:10.1080/14786440109462720; Hotelling, *J. Educ.
  Psychol.* 1933, 24, 417, doi:10.1037/h0071325 (`analysis/path_map.rs`).
- Physical constants: CODATA 2018, Tiesinga, Mohr, Newell, Taylor, *Rev. Mod. Phys.* 2021, 93,
  025010, doi:10.1103/RevModPhys.93.025010 (`domain/units.rs`).

## Reference data and testing only

MultiOptPy 1.21.2 and ASE are used only to produce reference data for tests, through the
scripts in `tools/golden/`; no code from them is included in mopt-rs
(`third_party/README.md`). The golden data and the comparisons are described in
`docs/source/migration_surfaces.md` and the files under `tests/golden/`.

## Open points

- Landau 1932 has no DOI; its volume and page are those of the reviews that cite it.
- The zero-point energy without resonances (`vib/vpt2.rs`), the replicas of the environment
  (`pes/oniom/micro`), the smooth switching of a potential at its cutoff, and the kernel
  contraction of semi-Markov states (`kinetics/semi_markov.rs`) are described in their files;
  no paper is attached to them.
- The tables called "Lindh 2007" are those of xtb, under the name xtb gives them
  (`model_hessian/internal.rs`).
