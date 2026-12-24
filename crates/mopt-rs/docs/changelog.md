# Changelog

The changes of mopt-rs that a user can see, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the versions usually follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html), except where a release says
otherwise.

This file is the source; `docs/source/changelog.md` and the copy in the Python package are
made from it by `tools/docs/sync_package_docs.py`.

## [2.6.0] - 2026-12-24

### Added

- **Mode kill within the seam of two states**: a search for a crossing point that ends at a saddle
  point on the seam goes on down the seam, and the saddle point is kept. On by default in `run_automecp`
  (`"mode_kill": false` in `step2_settings` switches it off); off by default in `run_mapper`
  (`crossing_mode_kill`) and `optmain -mf opt_mesx|opt_meci` (`-modekill`).
- **Saddle points on the seam have names of their own**: `SSP0`, and `2SSP0`, `3SSP0`, ... by the number
  of their imaginary modes within the seam, in place of `MECP0` or `MECI0`.
- **Infrared intensities** (`optmain -ir`, `freqmain -ir`): from central differences of the dipole
  moment of the density, for the built-in g-xTB and the GFN methods; in `normal_modes.txt`,
  `infrared.csv` and the section `[INT]` of the Molden file, from which `moledit` draws the spectrum.
- **The HTML pages carry a Content-Security-Policy**: a page loads nothing from elsewhere and sends
  nothing out, whatever the text of an input file in it; scripts and styles of the page itself, images
  in it and downloads from it work as before.
- **The Hessian of a vibrational analysis as a file** (`-save_hessian`): `hessian.npy`, which `-ih` of
  `optmain`, `ircmain` and `freqmain` reads.
- **The Molden files of GFN0-, GFN1- and GFN2-xTB hold the orbitals** beside the normal modes, as
  those of g-xTB do.
- MCP server: questions about chemistry. `find_property` takes a question in plain English or Japanese ("How strong is the
  C-O bond of ethanol?") and answers with the tools to call, their arguments, the files with the numbers, how to read
  them, and their limits, for 25 properties from geometries to barriers; the prompt `answer_question` leads a client
  from the question to the answer.
- `CITATION.cff`, the DOI of the release in the README, and the DOI of all versions
  (10.5281/zenodo.25033971).
- The crates can be published on crates.io: `mopt-rs`, `mopt-chem` and `mopt-descriptors` have
  their metadata, and what the `mopt` program embeds lies in its crate.
- `deny.toml`: a dependency, direct or not, must have a licence that can be combined with
  GPL-3.0-or-later. A test of the repository and a workflow (`cargo deny check`, which also looks
  for known vulnerabilities) refuse any other.
- Report of `run_mapper`:
  - "Network: whole" in the kinetics contracts everything that a start reaches (RCMC) and groups
    the states into the superstates of the contraction, as a table and as colours of the figures;
  - the temperature of the free energies can be changed again (`G(T) = G(T0) - (T - T0) S`);
  - "Save all structures and paths (.zip)", and `run_mapper --export RUN_DIR` for the same archive
    with every path in full;
  - a warning where the sets of PCCA+ are no metastable states (no clear gap, blurred memberships,
    negative rates between them).
- `run_mapper`, fewer searches of transition states (`-map_opt ts_searches=...`, `all` by default):
  `none` explores by the paths alone and keeps their maxima (path peaks) and paths; `unless_fast`
  leaves out the transition state of a step whose path shows it to be faster than `fast_rate`.
  The peaks stand for the transition states, as upper bounds, in the figures and the kinetics, and
  `-remap RUN_DIR` searches the transition states from them (`method_peaks=all`: from every path peak).
- `run_mapper`, the choice of the next minimum: `priority=pareto`, and a rule of one's own as a
  Python class, `priority=python:MODULE:CLASS`.
- Energy decomposition of the fragments of a structure or a path: `edamain`, and `-eda` of
  `optmain` and `ircmain` (off unless given). Distortion and interaction with every calculator;
  with the built-in g-xTB also the electrostatic, exchange-repulsion, orbital and dispersion parts
  of the interaction (R, U, RO, G). From Python `mopt_rs.eda`.
- `-constraint_method nullspace` with a variable cell (`-vc`).
- `run_biasopt`: structures that are held fixed (`"fixed": true`). Experimental: the parameters of
  model substituents of g-xTB (`caps`) as parameters of the model, a section `model_ligand`
  that fits them to real ligands, and the ranking of the species by the objective they give
  (`"match": {"by": "objective"}`) with the error to be expected (`expected_error`, `max_error`).
  A page of their own describes the use and the specification (`model_ligands`), an example is in
  the quick start (`model_ligand`), and the parameters of 24 phosphines are built in
  (`"table": "builtin:phosphines"`).
- `run_biasopt`: the recommendation (`match`) is a section of `biasopt_report.html`, as a figure
  and as a table with the parameters and the expected errors, for species of any kind from a table
  of the user, a built-in one, or the stage `learn`. A run of `optimize` with a `domain` names the
  species nearest to its result. The page also says what the names mean, what holds the
  parameters, and when two stationary points have become one structure.
- `run_biasopt`: barrier functions that keep all parameters together in the part of the parameter
  space the species of a table fill (`"optimizer": {"domain": FILE}`), so that they cannot run away.
  The log warns of parameters without a range and names what the barriers hold at the end.
- `-mlig NAME DONOR,MODEL_ATOMS`: a model ligand by its name in every command with a calculator and in
  `run_autots` and `run_mapper` (experimental; built-in g-xTB only). The name is one of the built-in table or
  `TABLE.csv:NAME`.
- `-mlig` for chelating ligands: `own=ATOMS` names the atoms of the bridge, which do not feel the bodies of
  their own ligand. A warning says when bodies act on neighbours of a donor atom that are not named.
- `-softbody`: the bulk of a substituent as one smooth body (experimental; used by the model ligands,
  with exact derivatives in the positions and in its constants): a sphere, an ellipsoid about its bond, or a
  flat ellipsoid such as a phenyl group needs, whose turn about the bond is averaged. `moledit` draws it. The model
  ligands take its attraction from the dispersion between the real substituents and inert probes (krypton, methane)
  far away, and then its repulsion from the probes nearby and from complexes, not from reactions.
- The page of `run_bde` shows the molecule: a click on a bond, or on its name in the table, gives its
  dissociation energies.
- `calculators.md`: a caution about g-xTB for small closed-shell molecules side by
  side (He, Ne, Ar, N2), and how to avoid it.
- The constants of `-aerp` and `-aerpv2` have exact derivatives (`-bias_derivatives`,
  `run_biasopt`).
- The dimer method in step 3 of `run_autots` and `run_mapper` and in `optmain` (`-opt dimer`): a
  search of a transition state with gradients alone. It starts along the path that gave the guess.
- `-neb_opt quadratic=on|off`: between two calculations a chain is relaxed on the quadratic models
  of its images, each within a radius of trust, so that good Hessians save calculations. It is the
  default with `-fc N`; where a setting does not go with it, the log says which.
- `etmain` between two separate molecules, by the procedure of the paper of EDEEL (RSC Adv. 2023, 13,
  32097): the crossings of the diabatic states of the pair at given donor-acceptor distances
  (`-et_distance`), the coupling from their energies, free energies, and the bimolecular rate
  constant. `-et_mult_crossing` gives other multiplicities at the crossing. `-et_rate pair` counts the
  barrier from the pair at the same distance, `-et_rate encounter` takes the electronic barrier with
  a precursor complex and the coupling by projection; both can have a solvent as a continuum (`-et_medium`: 20 solvents by name, with the source of
  their constants in `electron_transfer.md`, or numbers).
- `-cpcm` and `-alpb` work with `-os gxtb_rs` too (a name or a dielectric constant), so also in
  `etmain`. Calculators without a solvent model refuse them; before, some ran in the gas phase in
  silence.
- Quick start: four benzene molecules in a cell that changes, and water and carbon monoxide on a
  cluster of MgO (`run_mapper`).
- Every command writes its wall-clock time and the time it ended (UTC) at the end of its log and
  of its output, also when it stops with an error.
- `moledit`: any number of atoms can be chosen; the chosen atoms, the side of a bond or a whole
  molecule are moved and turned as one piece, by buttons or by dragging; the asymmetric (ovoid)
  ellipsoids of `-aerp` and `-aerpv2` are drawn (`moledit mol.xyz -aerp ...` or in the page).

### Changed

- A crossing search without constraints (`-mf opt_meci`, `opt_mesx`) steps within the null space of
  the seam by default (436 instead of 1054 gradients for seven molecules, both from the unit matrix);
  `-constraint_method projection` gives the steps of earlier versions.
- **Searches of a minimum start from a model Hessian** (`optmain`, the commands built on it, the class `Optimizer` of the
  Python package and `OptimizerSettings` of the Rust library; renewed
  every 50 iterations). From the unit matrix soft molecules and complexes stopped early, up to 6 kcal/mol above
  the minimum, or needed several times the iterations. `-modelhess identity` gives the start of earlier versions.
  Searches for crossing points (`opt_mesx`, `opt_meci`) start from the model `lindh`: a quarter fewer iterations in 65 searches.
  The model of minima is `lindh2007d3`, also for `-modelhess` without a name (before: `fischerd3old`, still a name to give).
- PyO3 0.30.1 (before: 0.23.5, in the range of the advisories RUSTSEC-2025-0020, RUSTSEC-2026-0177 and GHSA-36hh-v3qg-5jq4). Building from source needs Rust 1.87 or newer.
- `run_mapper` removes the directory of a job (`jobs/job_NNNNNN/`) when its results are in the
  network; the page, the log and the imaginary modes of the job stay. `-map_opt job_files=keep`
  keeps the directories as before.
- An IRC whose start has no exact Hessian finds the lowest mode there from gradients (step 4 of
  `run_autots` and `run_mapper`, `ircmain`) and stops with the reason when the curvature is not
  negative.
- `hessian_cache.bin` is no longer written. Within a run, the Hessian of the same structure on the
  same surface is taken from memory.
- The settings and reports of `run_autots` name files relative to the run directory.
- The crossing searches of `run_automecp` and `run_mapper` step within the seam (the null space of
  the branching plane) and close the gap by a Newton step. `-map_opt crossing_null_space=off` takes
  the projected gradient as before.
- The report of `run_mapper` is written once more when every other file of the run is, also after an
  interruption or an error. With `priority=kinetics` (`--use_rcmc`) its populations are then those of
  the whole network; they were those of the last choice of a minimum.

### Fixed

- `-modekill` (and `run_biasopt`, which uses it): ten displacements of 0.1 Bohr did not lead off the top of a soft
  mode such as a methyl rotation, and the run ended with an error. From the third on they grow, up to 0.5 Bohr.
- `run_mapper`: structure files of saddle points of higher order (`2SP000003.xyz`) that a killed run left
  behind are removed on a restart like those of the other nodes.
- **g-xTB: a Hessian no longer fails where the SCF ended at a flat saddle point in the orbitals**, such as
  the turn of the open p shell of an oxygen atom that has left (curvature -4e-6 Hartree). An SCF that
  goes on from the structure before can end there; it now goes down to the minimum, or starts
  anew, and says so. Seen with `run_automecp` on N2O and on FeO+ with H2, whose searches ended there.
- **`optmain -freq` and `freqmain` with model ligands warn** that the free energy is not that of the real
  ligand.
- `run_mapper` and `run_automecp` refuse an excited state of a calculator without excited states before the
  run directory is made and name calculators that have them; before, the first job stopped the run.
- `optmain -mf opt_meci`, `run_mapper` and `run_automecp` warn where the ground state is one of the two states of
  a conical intersection with `gfn0xtb` or `gfn1xtb`, whose Tamm-Dancoff states do not include it.
- `nebmain` and the paths of `run_autots` and `run_mapper`: structures so far apart that the chain between them would have
  more than 10000 images (a damaged coordinate, another order of the atoms) are refused; before, images were made
  without an end, with files that filled the disk.
- An xyz file that ends one line before its last atom is an error with a message; before, the program stopped with a
  panic.
- `run_mapper` and `run_automecp` say so where the way down from a conical intersection cannot converge because the
  intersection itself is the lowest point of the state.
- `gfn1xtb`: excited states at a structure with fractional occupations fail the job there; before, they ended the
  whole run.
- `run_mapper`: a setting of crossing points without `states` says that the states are missing, also where
  it is a number or `true`/`false`.
- `run_mapper` on a slab in a cell that is periodic in three directions kept every new minimum as a
  structure that came apart, because of the vacuum, and did not explore it. What a structure spans is
  compared with what the inputs span.
- The last digits of runs with the built-in GFN1-xTB and GFN2-xTB changed from run to run where structures
  are calculated at the same time (the images of a path, the states of `etmain`), and so could the end
  of a relaxation that starts from a symmetric structure: a self-consistent field could start from that of
  whichever structure was ready first. It starts from the nearest structure of the step before now, as with
  g-xTB. The jobs of `run_mapper` and the relaxations of `confsearch` that run at the same time no
  longer start from each other's either, with any built-in calculator.
- **Security:** the MCP server took `method=python:MODULE:CLASS` of `run_mapper`, which loads code, without
  `--allow-external` (also 2.5.0). It is refused now, as is the new `priority=python:...`, in options and in settings files.
  With PySCF it also refuses what PySCF runs as code: a `.pyscf_conf.py` in the directory, a basis set given as
  a text or a file, and `init_guess=chkfile`.
- **Security:** PySCF evaluates numbers of basis sets and the molecule of a checkpoint file as Python. mopt-rs
  switches the former off (`DISABLE_EVAL` of PySCF; numbers of a basis set must be plain numbers) and refuses a
  checkpoint file (`init_guess=chkfile`) with more than data in it, in every command.
- **Security:** the worker processes of a calculator (`workers=N`) imported modules from the working directory first,
  so that a file such as `json.py` there was run. They no longer do.
- The path of an external program is one word of the shell command that ASE runs (Gaussian on Linux: a path with a
  space failed), and the setting `label` takes letters, digits and `._+-/` only.
- **Security:** a text in a structure file with `<!--` and `<script` could break the report pages.
- `run_kinetics`: a tunnelling correction (`--corrections bell`, `eckart`, ...) was left out without a word when the
  annotations gave the imaginary wavenumber among `frequencies_cm1` only. It is taken from there, and the log names
  the steps to which a correction that was asked for is not applied.
- Values that mean nothing are refused with the name of the option: a trust radius (`-tr`, `-mintr`) that is not above
  zero (`-tr 0` stood still for all iterations, `-tr nan` ended in a crash) or a smallest one above the largest, negative
  cutoffs of the thermochemistry, steps, widths, times and temperatures of zero or less of `ieipmain`, `confsearch`,
  `nebmain`, `freqmain` and `etmain`, `--md-lag 0`, `upward_modes` 0, and a grid level that Psi4 does not have.
- `run_descriptors -desc dipole quadrupole esp_nucleus` with the built-in GFN0-, GFN1- and GFN2-xTB: the moments come from
  the density in the basis of the method. They came from point charges on the atoms, as the log said: 1.26 instead of
  2.27 debye for water with GFN2-xTB. The orbitals that these methods hand out have the order of functions of Molden files now.
- `-modelhess NAME` on molecules that lie apart: the model has no curvature between them, the step took these motions
  for rigid ones and left them out, and nothing moved whatever the force. A model Hessian has a curvature of at
  least 1e-3 Hartree/Bohr^2 along every inner motion now (`legacy_` models and `ts` stay as they are).
- `optmain` with an eigenvector constraint next to other constraints: started from a minimum, the run ended at its first
  iteration as converged with the targets of the other constraints unmet.
- `run_mapper` with ONIOM microiterations: the warning about a transition state that is given up because its gradient is
  above the limits at the start of the IRC names the setting that helps, `micro_tolerance_factor=0.1`.
- The prompt `optimize_structure` of the MCP server takes g-xTB unless a calculator is given (before: `lj`).
- `run_descriptors -desc NAME`: the log says where a descriptor is that is written in any case (`mulliken_charge`), and
  names those that the structure has nothing to compute on (a ring descriptor of water); both were passed over in silence.
- `nebmain -notsopt` says that it has no effect. The help of `-mintr` says that it is in Bohr, as `-tr`.
- `-cpcm` with PySCF (`-pyscf`) was ignored, so that the energy was that of the gas phase. It is the C-PCM of
  PySCF now, with a name or a dielectric constant; what it cannot do (`-alpb`, generalized references)
  is refused, and so are excited states in a solvent, whose gradients did not belong to the energy.
- `confsearch` dropped candidates whose optimization did not converge with a line in the log alone. The lowest
  is kept (`not_converged_lowest.xyz`), and a warning says so where it lies below every conformer.
- Report of `run_mapper`: the temperature could not be changed where only some of the minima had free
  energies.
- `python -m mopt_rs.cli COMMAND` did nothing and ended without an error; it runs the command, and
  `python -m mopt_rs COMMAND` does too.
- `run_biasopt`: a strength of a bias option that is zero and may not be negative is a parameter like
  any other; a minimum that became a saddle point at new parameters is left along its negative
  curvature instead of being refused.
- Report of `run_mapper`: on free energies a path was drawn as straight lines between its
  minima and transition states; it follows the IRC again. In a page with more paths than its budget
  of points, the paths beyond it had no curve; all of them are now thinned alike.
- `moledit`: a fifth atom chosen let the first one go.
- The built-in g-xTB starts the images of a chain from their own last states, so that the same run
  gives the same chain; before, the start depended on which image was ready first.
- A chain with a linear end structure is no longer turned about the axis of that structure.
- `run_mapper`, `run_automecp`: a meta-IRC that fails no longer costs the crossing point it starts from.
- `run_mapper`: an IRC that passes near another transition state on its way to a minimum was taken
  to end at that transition state (a TS–TS link). Networks made before have such links until they
  are made again with `-remap`.
- `-bias_derivatives`, `run_biasopt`: where an optimization ended with a gradient near its limit,
  the rotations of the molecule could stay in the response of the structure, and a minimum could be
  refused as having a negative curvature.
- Figures of a line whose points lie closer than the radius of their marks leave the marks out: the
  report of `run_autots` on a surface of two variables had 9 MB of them.
- `moledit`, `run_bde` and `run_descriptors` name the file that they cannot read.
- `nebmain` with constraints or fixed atoms (`-pc`, `-fix`): the tangents and the models of the images had
  parts along what is held, so that such a chain hardly ever came to rest. They are taken out, with
  the rotations about the fixed atoms.
- `nebmain` with fixed atoms: structures that came in different orientations are laid onto each other
  about the fixed atoms before the chain is built.
- `nebmain`: an end of the chain at rest in its minimum no longer leaves it on Hessian updates that are made
  of the noise of the calculator (a change of the gradient that the model predicts to 1e-4 Hartree/Bohr
  teaches nothing); and a chain whose ends have become the same
  structure is reported.
- Searches for conical intersections with the null-space method: where the two states met exactly, the
  step that closes the gap could be the quotient of two vanishing numbers, and the search left the
  seam and came back until its iterations were used up.
- `optmain`: a mode to follow whose number the structure does not have is reported,
  not silently replaced.
- `run_biasopt`: `optimize` with a domain ends with the known species nearest to its result, also when it
  runs alone; and a parameter was twice in the table of the course when a species table named it.
- `-xtb`: after a calculation whose diagonalization failed, the next one ended the whole program
  inside tblite 0.4.0, so that a `confsearch` stopped at a sample it would have left out.

### Security

- MCP servers: the settings in a copied file are checked whatever the name of the file and also behind a byte order
  mark; a `.json` file that is not valid JSON is not copied. Before, settings in a file with another ending, and
  in the Python server also those that Python could not read but the program could, went to the job
  unchecked.
- JSON files nested deeper than 128 levels, and bias expressions nested deeper than 200, are errors; before, they used up
  the stack and ended the program, also the MCP server. A damaged row number in a Hessian file or atom number in a `.mol`
  file no longer decides how much memory is taken.
- The worker processes of the calculators (`-parallel N`, `-calc_opt workers=N`) no longer
  exchange pickled objects, whose reading can run code. They exchange messages of named fields
  with fixed types, checked for type, shape and size on both sides; anything else is refused. An
  option that is an object or a function cannot be given to a copy of a calculator; the error
  names it.

## [2.5.0] - 2026-12-09

### Added

- **The null-space method of the hard constraints** (`-constraint_method nullspace`, the
  default; see Changed). The steps of the methods with a Hessian (RS-I-RFO with every
  updater and the `_block` methods, RS-P-RFO, P-RFO, `newton_<updater>`, the multi-fidelity
  RS-I-RFO, CCQN) are taken in an orthonormal basis of the null space of the constraint
  gradients, the rigid motions of the structure (six, five for a linear molecule, three
  translations in a periodic cell; with constraints that pin the frame, also in a periodic
  cell, the rigid motions that keep them) and, in a search for a crossing point, the branching
  plane: the reduced gradient and the reduced Hessian of the Lagrangian `Z^T (H - C) Z`,
  without the stiffness across the constraints that the projection adds. The basis is built
  anew at every structure (`math::null_space`: frozen atoms and fixed components by index, the
  other directions by a singular value decomposition with the relative rank tolerance 1e-8);
  the log says how many coordinates are free and how many directions are redundant, and notes
  nearly parallel ones; where the constraints leave nothing free no step is taken (as with the
  projection). Methods without a
  Hessian take the same steps as with the projection (said once), and so does the HiSD that
  continues a mode kill; `mnewton_<updater>`, `hisd` and `ggad` at a saddle order, and a
  variable cell refuse it with the reason. CCQN takes its axis (the lowest mode within the constraints, the reactive
  bonds, the midpoint, a direction) into the basis; an axis along the constraints is an error.
  - `ircmain`, `optmain -irc`: the steps of LQA within the null space; HPC takes the same
    steps with both methods (its predictor with the stiff Hessian, its corrector on the
    interpolant within the constraints; see Fixed), the minimizations on
    hyperspheres of GS2 and of the correction of the first step in one basis of the radius and
    the constraints together; mode kill, the final approach, the limit of the bend and the
    couplings of the curvature of the path take the Hessian within the null space.
  - `freqmain`, `optmain -freq` and the vibrational analyses of the workflows: the Hessian of
    the Lagrangian diagonalized within the null space; only the vibrations within the
    constraints are listed (the same wavenumbers as the projection; with fixed atoms those of
    the partial Hessian of the other atoms in the frame of the fixed ones, less the rotation
    about the line of two fixed atoms).
  - Every command built on `optmain` (`relaxedscan`, `confsearch`, `orientsearch`, the
    follow-up optimizations of `nebmain` and `ieipmain`, ONIOM microiterations), the key
    `constraint_method` of `shared_settings` and of every step of `run_mapper` and
    `run_autots`, Python (`Optimizer(..., constraint_method=...)`,
    `irc_path(..., constraint_method=...)`). The chains of `nebmain` and `ieipmain` and the
    dynamics of `mdmain` keep their constraints as before (no step with a Hessian) and say so.
  - Measured with the built-in g-xTB (`docs/source/quickstart.md`): the same constrained
    minima, transition states, IRC ends and wavenumbers as the projection; HNO on its
    singlet and triplet surfaces with the N-O distance held: a crossing point in 8 iterations
    (18 gradients) against 37 (76).
- **`-pc oop c,a,b,d`**: the out-of-plane angle of `-uc oop(c,a,b,d)` (the angle of `a` above
  the plane of `b` and `d` around the centre `c`; one function for both), targets beyond 80
  degrees refused; **`-pc improper i,j,k,l`**: the improper angle with the centre `i` (the
  dihedral `i-j-k-l`, as CHARMM). Both in `-pc` and `-pc manual` (degrees), in the follow-ups
  of the chains, the mapper reports, and a variable cell.
- Documentation: the settings pages of `run_mapper` and `run_autots` list every kind of
  `projection_constrain` (with `oop` and `improper`) and the key `constraint_method`, with an
  example of a settings file; `run_automecp`'s page says where crossing points within
  constraints are searched; the option reference gives every kind of `-pc` (it had MultiOptPy's
  one-line help); `optimization.md` has a table of the kinds of `-pc` and a section on the two
  methods; the quick start has an example of both (`examples/quickstart/constraints_nullspace/`).
- `run_mapper` and `confsearch` say in their logs when the null-space method keeps the
  constraints (their jobs keep no log of their own).

### Changed

- **The hard constraints are kept within their null space by default**
  (`-constraint_method nullspace`; `-constraint_method projection` is the method up to 2.4.1, and
  the key `constraint_method` of the settings files and the keyword of Python take it as well).
  In every measured case both give the same stationary points, IRC ends and wavenumbers, and the
  null space needs fewer iterations for a crossing point within constraints
  (`docs/source/quickstart.md`). Where the null space does not apply (a variable cell,
  `mnewton_<updater>`, `hisd` and `ggad` at an order, a crossing search in other than Cartesian
  coordinates) the default keeps the constraints by projection and says so once; given
  explicitly, `nullspace` is refused there with the reason. Runs without hard constraints are not
  changed. A search of order 1 with a frozen atom no longer keeps the rotations about that atom
  in its steps: on a Lennard-Jones cluster with atom 3 fixed and a held distance the searches
  from the estimates of GNT and SE-GSM had "converged" at the energy of the first minimum; they
  now reach the constrained saddle 0.24 mEh above it (one imaginary frequency; test
  `constrained_saddles_ieipmain`).
- **HPC updates its Hessian with Bofill's formula** instead of BFGS (MultiOptPy's, applied where
  `s.y > 1e-10`). The path starts at a saddle point; BFGS presumes a positive definite Hessian,
  skipped the updates with negative curvature and could not hold one, and the interpolant built
  on it ended paths where they are not stationary: HCN (g-xTB) with its carbon or its nitrogen
  atom fixed "arrived" after 18 points at -93.389 and -93.394 Eh (the minimum: -93.4356), with
  its C-H distance held at the energy of the transition state after 11 points. With Bofill's
  formula (SR1 and PSB) these reach the minima; without constraints the paths of HCN end at the
  same minima in the same number of points. Measured against FSB as well, which ended one side
  of HCN without constraints (GFN0-xTB) halfway down. LQA keeps FSB (the same ends as Bofill's
  in 28 runs of HCN with and without constraints).

### Fixed

- **Crossing points within constraints were not crossing points.** A search for a crossing
  point by gradient projection (`-mf opt_mesx`, `opt_mesx_2`, `opt_meci`) with hard
  constraints projected the pseudo-gradient of the combiner onto the constraints afterwards.
  Where the difference gradient is not orthogonal to the constraint gradients the two
  projections do not commute, and the projected pseudo-gradient vanished where the gap term
  and the mean gradient cancelled: HNO with the N-O distance held "converged" in 26 iterations
  with its two states 7.6 mEh (4.8 kcal/mol) apart. The gradient within the constraints is now
  `2 dE P_c x1 + P_cb g_m` (`P_cb` the projection that removes the constraint gradients and the
  branching plane together), which vanishes only at a crossing point that is stationary within
  the seam and the constraints, and the multipliers of the constraints are those of the joint
  fit of the mean gradient. Now: the states 5.2e-5 Eh apart at the normal criteria
  (projection, 37 iterations) and 4e-9 Eh (null space, 8 iterations), at the same point. A
  difference gradient along the constraints (no way to the seam within them) is an error.
- Four messages (`run_bde`: the constraints of a molecule, a multiplicity that failed, a
  displaced saddle point; the slow eigenvectors of the master equation) had lost the line
  break of their continuation and carried a run of blanks in the middle.
- `irc.md` said that `ircmain` takes no constraints; it keeps them along the path.
- **HPC within hard constraints.** The interpolant of the corrector took the Hessians with the
  stiffness across the constraints. On a curved surface (a held distance) a step of 0.1 lies some
  6e-4 off the tangent plane, and the stiffness turned that into a gradient across the surface
  ten times the one along the path of HCN: the descent of the corrector went back and forth
  across the surface, the corrected points hardly moved, and the energy of the stiffness in the
  interpolant ended both sides by an oscillation (`-pc bond 1,2`: 226 gradients; `-fix 2 -pc
  bond 1,3`: 354). With a fixed atom the corrected steps were 0.02 to 0.08 long for a step size
  of 0.1. The interpolant now has the gradient and the Hessian of each point on the surface
  there, without the stiffness, the corrector descends within the tangent plane, and the
  gradient of the corrected point is the one on the surface: 80 and 54 gradients to the minima,
  and steps of the full length.
- 2PSHS with a constraint that flattens out far away (`-uc "dist(1,3) - dist(2,3)"` with the three
  atoms free) could put a point of a sphere 1e16 Bohr away, where the constraint holds again: a
  point farther off the tangent space of the minimum than four times its distance from the
  minimum within it now ends the search as one that can no longer follow the constraints.

## [2.4.1] - 2026-12-08

### Changed

- The report of `run_mapper` holds its temperature at that of the free energies: they are
  computed at `temperature_K` and `pressure_Pa` (or `concentration_molL`) of the run, and the
  page took 298.15 K (the default of `-report_opt temperature`) for its populations and analyses
  where the run had 300 K (the default of `temperature_K`). A page with free energies now takes the
  temperature of the run (a different `-report_opt temperature` is noted as not used), and on
  "Energies: free" the temperatures of the kinetics of paths and of the transition path theory are
  held there and say so; only the time can be changed. The run writes the conditions to
  `free_energy_conditions.json`, which `run_mapper --report` reads (for an earlier run: its
  `-temperature`, `temperature_K`, `pressure_Pa`, `concentration_molL`, else 300 K and 101325 Pa).
- The analyses of the report (transition path theory, rate control, metastable sets) take the
  free energies only where every minimum shown and every saddle point of its links has one;
  otherwise the electronic energies, and the page starts on them and says why. In 2.4.0 a link
  whose saddle point had no free energy was left out, so that on the free energies two states
  joined by crossing points were not joined.
- **Crossing points have free energies, by default** (`run_mapper` with `states`,
  `run_automecp`). Every crossing point that the check within the seam analyses
  (`crossing_seam_check`, on by default) keeps the vibrations it found there (`3N - 7` for states
  of different spin or charge, `3N - 8` for a conical intersection; imaginary ones negative; no
  further Hessian) and gets the free energy of a transition state from them, the direction
  across the seam in the place of the imaginary mode (non-adiabatic transition state theory:
  J. C. Lorquet, B. Leyh-Nihant, J. Phys. Chem. 1988, 92, 4778; J. N. Harvey, M. Aschi, Phys.
  Chem. Chem. Phys. 1999, 1, 5555; J. N. Harvey, Phys. Chem. Chem. Phys. 2007, 9, 331). Its
  electronic degeneracy is the number of spin channels in which its two states are coupled,
  `min(2S1 + 1, 2S2 + 1)` (the electronic degeneracy factor of rate theory: D. G. Truhlar, J.
  Chem. Phys. 1972, 56, 3189); the minima keep their own `2S + 1`, and the kinetics of a mapper
  network takes the same degeneracy for a crossing edge (before: the multiplicity of the first
  state). A Landau-Zener coupling for a singlet/triplet crossing is the root of the sum of the
  squares over the three triplet components. The vibrations and free energy of a conical
  intersection whose branching plane has two directions are an estimate (the curvature of the
  coupling within the seam is left out): `energy_basis` `free_estimate` in `nodes.csv` and
  `automecp_summary.csv`, `frequencies_estimate` in the network file, `(estimate)` on the page of
  `run_automecp`. `crossing_free_energy=off` gives the numbers of 2.4.0. Changed numbers: in the
  HNO example (g-xTB, 300 K) the singlet/triplet crossing points are at G 23.69 and 45.31
  kcal/mol (electronic 25.55 and 48.18) and the kinetics no longer puts their electronic
  energies among free energies (the crossing rate constants rise by about 3e4);
  `automecp_summary.csv` has four more columns at the end (`free_energy_hartree`,
  `free_above_end_1_kcal_mol`, `free_above_end_2_kcal_mol`, `energy_basis`).
- The table of the minima lists them by population, the largest first (that of the kinetics of
  the run where it has one, else the Boltzmann one); they were in the order of their electronic
  energies, which on free energies looked unordered.

### Fixed

- An IRC with a frozen atom (`-fix`), alone or with another hard constraint, could fail: on the
  transition state of HCN/HNC with the nitrogen atom fixed (GFN0-xTB) the path left the plane of
  the molecule at its eleventh point, crept, and stopped with "eigendecomposition failed:
  NoConvergence"; with a bond held as well (`-fix 2 -pc bond 1,3` or `1,2`) it stopped with "the
  next point of the path is not finite". Every update of the Hessian along the path took the
  stiffness across the constraints from a diagonal that already held the stiffness of the point
  before, so it grew a hundredfold per point (5e3, 5e5, ... 5e51 after 26 points), and its
  rounding gave curvatures of -1e13 across the plane. The stiffness is now taken from the
  Hessian on the surface of the constraints, as the documentation of the IRC within
  constraints said: both sides reach HCN and HNC in the plane, with either atom fixed, and the
  combinations reach their minima within the constraints. Paths without constraints are
  unchanged (the same files); with the carbon atom fixed the ends have the energies of 2.4.0 to
  1e-6 Hartree. The IRC of `run_autots` (step 4), `run_mapper` and `optmain -irc` is the same
  code. Step 4 of `run_autots` now also
  takes a failed decomposition of linear algebra in an IRC as the failure of that transition
  state (it goes on with the others) instead of stopping the run. open_issues.md loses the
  entry of a frozen atom with another constraint in an IRC.
- Degrees of rate control of the report of `run_mapper` ("What controls the rate") with a fast
  pre-equilibrium: two conformers of cyclooctatriene that interconvert at 7e7 1/s showed
  X(EQ0) = -16999 and X(EQ4) = +16998 at t = 2.1e6 s (exact: -0.49896 and -0.49888). Every
  degree was a fast rate constant times the difference of two entries of the Van Loan integral
  of the whole network, which agree to `1/(k t)`; the error grew as about `3e-18 (rho t)^1.5`
  (2e-9 at `k t = 1e6`, 2.9 at 1e12). The states that relax much faster than `t` are now
  eliminated first (the greedy order and the subtraction-free elimination of RCMC), the integral
  is that of the superstates, and the degrees of every original step and state follow in closed
  form from the derivatives of the elimination (no difference of order `k t`); the number of
  states eliminated is the one with the smallest estimated error. Without fast states the
  numbers are those of 2.4.0. Against 80-digit references the new degrees agree to 1e-12 where
  the old ones were off by 1e4; `run_kinetics --sensitivity` (another code) was right and is
  unchanged.
- `run_descriptors` gives no ionization potential, electron affinity, `mu`, `eta` and `omega`
  for the built-in force field and model potentials, which have no electrons, nor for GFN0-xTB,
  which is not self-consistent: in 2.4.0 water gave an IP of 42 eV with GFN-FF and of 52 eV with
  GFN0-xTB (an EA of +32 eV), from energies of the ions that are not those of one electron less
  and more. `descriptors_missing.txt` says why; GFN0-xTB still gives the charges, bond orders and
  condensed Fukui functions. An error of a structure that cannot be computed no longer repeats
  "the electronic descriptors".
- `moledit smiles`, `moledit edit` and `moledit relax` write the line `charge multiplicity` of a
  charged or open-shell structure (the second line of the xyz file, which every command reads):
  the SMILES of a cation such as `c1cc[nH+]cc1` was written there and the file was read as a
  neutral molecule, and an edit or a relaxation of a file with that line wrote its comment after
  it, which lost the state. A neutral singlet keeps the comment as before. `moledit edit` and
  `moledit relax` take the charge and multiplicity of that line of the input where `--charge` and
  `--multiplicity` are not given.
- `run_descriptors -desc cpsa`: the charged partial surface areas changed when the molecule was
  turned, by about a per cent and up to 6 % (the PNSA1 of cyclohexane, 11.7 or 12.4 Angstrom^2),
  since the points of the surface lay in the laboratory frame; they lie in the frame of the
  principal axes of the atoms now. The other descriptors of `-desc all` were checked on 14
  molecules (an atom, N2, CO2, water, CH3, NH4+, CuCl4 2-, ethanol, benzene, naphthalene,
  caffeine, cyclohexane, aspirin, pyridinium): every value finite, the same after a turn and a
  renumbering of the atoms (the molecule-level ones), but for the condensed Fukui functions of
  NH4+, whose triply degenerate orbitals the ions break one way or another, and the charged
  partial surface areas of molecules whose principal axes are not unique (N2, CO2, NH4+,
  CuCl4 2-), which still move by 0.06 to 0.5 % with the points of the surface.
- Structures from SMILES (`moledit smiles`, `run_mapper -smiles`, `mopt_rs.chem`, the page of
  `moledit`): saturated six-membered rings are built as chairs. The layout of a ring held its
  bonds and angles only, which a chair and a boat satisfy alike, and UFF kept what a start fell
  into: cyclohexane came out as a twist-boat (theta 90 degrees) from the seeds 0 (the default)
  and 1, as did oxane and 1,4-dioxane, and g-xTB optimized it to the twist-boat minimum. Such a
  ring now starts from the layout puckered as a chair (fused rings as two chairs), and the
  three distances across it are held at those of a chair (bridged rings, whose bridges set
  their shape, are left as they were); a test builds seven such molecules from six seeds each.
  The WebAssembly module of the page is built again.
- `run_biasopt`: a measure or a parameter named like a function or a constant of the grammar
  of `-ubias` (a measure `bla`, the descriptor `bla`; a parameter `deg`) is refused when the
  settings are read, by every stage; the stage `evaluate` took it and `optimize` stopped at the
  objective.
- The Python package installs every `run_` command with a hyphen as well: `run-mapper`,
  `run-autots`, `run-automecp` and `run-rcmc` were missing (2.4.0 had `run-kinetics`,
  `run-biasopt`, `run-bde`, `run-descriptors`). The log of `run_mapper` names the temperature of a
  kinetic priority (`rcmc_temperature_K`, `kinetics_temperature`) where it said that of the run.
- Report of `run_mapper`: since 2.4.0 the circles of the species ("Circle", "A circle per
  species") with their names, the surface behind the map of a surface of two variables, the IRC
  drawn as curves on it, and the bands of the states ("Layers") were drawn at NaN and did not
  show. The pass that moves the labels apart declared variables named like the offsets of the
  figure, which hid them from the whole drawing.
- Report of `run_mapper` on free energies: the chart of the IRC of a node is that of the
  electronic energies (as the IRC is) and says so, with its marks at the electronic energies
  (they were at the free energies, off the curve); a path is drawn from the free energies of its
  minima and saddle points. The panel of a crossing point no longer draws its chart at NaN. The
  relative energies, "the lowest minimum" and the highest points on the way are counted from the
  lowest minimum on the energies shown (they named EQ0, the lowest electronic energy). The text
  of the kinetics of paths names the energies shown. The lowest energies of the species and of
  the groups in "Show", in the list of the groups and in the legend of "Circle", and the barrier
  of the slider of "Focus", are those of the energies shown (they stayed electronic).
- Report of `run_mapper`: an energy missing from the data (written as null) was taken as 0 by
  the script; it is not a number now and the link or node is left out, as mopt-rs does. The
  figure of the slow relaxations could loop without end (the page hung) for a rate of zero or
  below the smallest number. The titles of the axes of the principal components of a surface of
  more than two variables no longer say Å amu½.
- The 3D viewer of the reports: a mode chosen again added its pointer and wheel listeners again.
- The job pages of `run_mapper` on a model surface (`mb2d`, `six_hump_camel` and the other
  objectives of plain variables): the viewers of the transition state and of its IRC read the
  lines `x -0.82`, `y 0.62` as atoms without coordinates, drew at NaN and stopped the script of
  the page with an error. A point of plain variables is given with its values in a note now (the
  viewer script also passes over a frame without three coordinates on every line).
- The documentation comments of 18 items had links that rustdoc could not resolve or that led to
  private items (warnings of `cargo doc`, also on Read the Docs); `cargo doc` of the workflow
  `docs` now fails on a warning.

### Added

- The pages of mopt-rs are checked in a browser: `tools/html/check_pages.py` opens a page in a
  headless Chrome, Chromium or Edge with `tools/html/page_check.js` and works every control in
  turn (every button, every option of every list, the boxes and sliders, the first nodes of the
  figures and rows of the tables), and fails on an uncaught error, a drawing call with a
  coordinate that is not finite, NaN or undefined in an SVG figure or the text, or a report whose
  script computes other kinetics than mopt-rs (`checkKinetics`). `crates/mopt-rs/tests/html_pages.rs`
  writes the reports of `run_mapper` (a surface of two variables, the six-hump camel function, HNO
  in two spin states) with their job pages, `run_autots`, the editor of `moledit` and the pages
  of `run_bde`, `relaxedscan` and `run_biasopt` from the quick-start examples and checks them where a browser is found; the workflow `html-pages` runs it
  with Chrome. This check finds the fault of 2.4.0 above in the page of that version.
- Pipes into `moledit`: `moledit -` reads the structure from standard input (an xyz or a
  Molden text, saved as `moledit_stdin.xyz` or `.molden`), and `optmain`, `ircmain` and
  `nebmain -print_xyz` write their result there (the optimized structures, the IRC path, the
  last chain), `freqmain -print_molden` its Molden file with the normal modes, with the log on
  standard error: `optmain mol.xyz -os gxtb -print_xyz | moledit -`; any xyz text as well
  (`cat mol.xyz | moledit -`, lines of atoms alone included). A pipe closed early by its reader
  (`| head -n 1`) ends the writing quietly (the usage of `mopt` printed into it no longer
  panics); `-` without a pipe is refused instead of waiting for the keyboard; a byte order
  mark, UTF-16 and CR LF in the pipe are taken. The other commands do not take the options.
- `crates/mopt-rs/tests/descriptor_derivatives.rs`: the differentiable descriptors on real
  molecules and at the symmetric structures where they are least smooth (planar benzene, the
  chair, a metal over the centre of a ring, the sandwich and T-shaped dimers, a C-H on the axis
  of a ring, methane, PMe3 on nickel, toluene and tert-butylbenzene): finite values, gradients
  and Hessians there; gradients of every automatic input and gradients and Hessians of every
  function of `-ubias` against central differences off them; the same values for every
  numbering of a ring; and values of known structures (HOMA, the puckering amplitude of the
  chair, the moment ratios of benzene and methane, the Tolman cone angle of PMe3, the Sterimol
  parameters of methyl and tert-butyl).

## [2.4.0] - 2026-12-08

### Note

- **Breaking changes in a minor version**, as in 2.3.0: settings files of `run_mapper`,
  `run_autots` and `run_automecp` written for 2.3.0 may need the method and the step blocks
  named below. Read the list before upgrading.

### Breaking changes

- `run_mapper` needs its way of exploring by name: `method` in `mapper_settings` or
  `-map_opt method=NAME`. There is no default any more (up to 2.3.0 `afir_ts`, and `addf` for
  plain variables). A run without it stops and prints the list of the names. `-merge` needs none.
  A settings file written for MultiOptPy runs as before with `"method": "afir_ts"` and
  `"step2_settings": {}`.
- `run_mapper`: the settings file must have `step1_settings`, `step3_settings` and
  `step4_settings`; an empty block `{}` takes the defaults (`-single_points` needs
  `step1_settings` only). Without `step2_settings` the paths are not relaxed; up to 2.3.0 they
  were relaxed by NEB by default.
- `run_autots`: `step1_method` must be named when step 1 runs. There is no default (up to 2.3.0
  the push of `manual_AFIR`); a run without it stops and prints the list of the methods. `-ma` on
  the command line names the push.
- `run_autots`: a step whose block is absent is skipped. Without `step1_settings` the input is the
  path; without `step2_settings` the maxima of the first path are evaluated once on the surface of
  step 3; without `step3_settings` the run ends with the candidates; without `step4_settings` no
  IRC runs, even with `--run_step4`.
- `run_autots` on plain variables refuses `afir_ts`; it ran `dsafir` without saying so.
- `run_autots` refuses unknown top-level keys of the settings file, with the list of the known
  ones (`mapper_settings` and `ts_conformer_settings` are reported and not used). The top-level
  switches (`check_frequencies`, `html_report`, `skip_step1`, `run_step4`, `skip_to_step4`) take
  JSON booleans or the words `true`, `on`, `yes`, `1` and `false`, `off`, `no`, `0`, `none`;
  anything else is refused. Up to 2.3.0 both were passed over and the default held.
- `run_automecp`: `step1_settings` and `step2_settings` are required (an empty block `{}` takes the
  defaults). Without `step3_settings` no meta-IRC runs from the crossing points.
- `run_automecp` starts from the input structure as it is given: it is not minimized or checked,
  and its energy is that on its own state, so the energies of a run are relative to the input
  structure. `step3_settings` applies to the ends of the meta-IRC only. `run_mapper` still
  minimizes every input.
- `run_automecp` takes its first state from `step1_settings`, else from the line
  `charge multiplicity` of the input file, else the neutral singlet, as every other command
  reads it. It took the neutral singlet unless `step1_settings` named a state.
- `run_mapper` with `kinetics=on`: the kinetics at the end uses the rate theory `auto` by default
  (free energies from the wavenumbers the nodes keep; the electronic energy for a node without
  them) instead of `eyring` on electronic energies. `kinetics_rate_theory=eyring` gives the rates
  of 2.3.0. `kinetics_energy` keeps its default `electronic` and applies to `eyring`. The search
  itself keeps the energies of 2.3.0 (see `queue_energy` under Added).
- `run_mapper`: `nodes.csv` has a new column `energy_basis` after `free_energy_hartree`.
- Vibrational analyses write one Molden file, `<stem>.molden`, with the normal modes instead of
  the directory `vibration_animation/` (one xyz animation per mode): `optmain -freq`, `freqmain`,
  `confsearch -freq` (`vibrations/EQ<k>/EQ<k>.molden`) and steps 3 and 4 of `run_autots`; the
  analysis within a seam writes `<stem>.molden`, `freqmain -partial_atoms`
  `partial_hessian/partial.molden`. Scripts that read the old files must read the Molden file.
- `run_mapper` writes `jobs/job_*/ts_mode_TS<k>.molden` instead of `ts_mode_TS<k>.xyz`;
  `ts_modes.csv` names the new file. The job pages of older runs still show the old files.
- The growing string (`-gsm`, `-se_gsm`, and the methods `gsm` and `se_gsm` of the workflows)
  climbs in another way by default (`climb=line`): the climbing node steps across its tangent as
  the other nodes do, and along it towards the maximum of the energy, by Newton steps on the
  curvature of its last two steps within a trust length that halves when the maximum is passed.
  The old climb could make the node circle the top. Over 12 strings of C8H10 with g-xTB (7 to 13
  nodes; Cartesian with the straight line or LST, and TRIC) 11 converged with 759 gradients on
  average, against 6 with 1434 before; SE-GSM the same. `climb=inverted` keeps the climb of 2.3.0.
- `run_mapper` (and `run_automecp`, which runs on its driver) takes a crossing point (MECP, MECI)
  found again for a known one when the structures agree and the energies agree within the
  tolerance of minima plus 1e-3 Hartree. The energy of a crossing point is the mean of the two
  states, and searches that converge to one point end on either side of the seam within the gap
  they allow. Networks with `states` can have fewer crossing nodes than with 2.3.0 (N2O with
  g-xTB: three ends 0.0004 Angstrom and 0.06 to 0.11 kcal/mol apart were three nodes).
- Bias expressions (`-ubias`, `-uc`, collective variables, `run_biasopt`): the names of the
  geometric and steric descriptors are reserved words (`homa`, `bla`, `poav`, `julg_index`,
  `cone_angle`, `buried_volume`, ..., and `radius_of_gyration`, `npr1`, `npr2`, `asphericity`).
  An expression that used one of them as a variable or parameter name must rename it.
- `moledit` takes the words `smiles`, `edit`, `relax`, `descriptors` and `page` as actions: a
  structure file with one of these names must be given with a path (`./edit`).

### Added

#### Workflows: `run_mapper`, `run_autots`, `run_automecp`

- New ways of exploring in `run_mapper`, by name: from one minimum at a time `se_gsm` and `gnt`
  (the pairs of atoms of `afir_ts`, each followed by the single-ended growing string or the
  growing Newton trajectory from the minimum), beside `afir_ts`, `addf`, `nanoreactor` and
  `upward`; between minima (two or more inputs) `ds_afir`, `gsm`, `fsm`, `ieip`, `idpp` and
  `geodesic`. The inputs are joined pair by pair (`method_pairs=adjacent`, the default, or `all`),
  and every minimum found on the way is paired with the known ones (`method_pair_neighbors`,
  `method_attempts`, `method_path_KEY`). Names take any case and `-` for `_` (`DS-AFIR`).
  `docs/source/mapper.md` lists the ways side by side.
- `run_autots`, step 1: `se_gsm` (driving coordinates `use_se_gsm`), `gnt` from one structure
  (bonds `gnt_vec`), `idpp` and `geodesic`; the reactant and the product may be two input files.
- The growing Newton trajectory of the workflows goes on over its maxima: along bonds until every
  pair is within `stop` times the sum of the covalent radii of its atoms (1.1, as `se_gsm` forms
  its bonds), or towards a second structure until it reaches the plane of that structure; every
  maximum on the way is an estimate. The `gnt` path of the mapper is relaxed by `method_relax`
  when `step2_settings` is given. `ieipmain -gnt` keeps the end at the first maximum unless
  `-ieip_opt gnt_stop=SCALE` is given.
- Inputs from SMILES: `run_mapper -smiles S1 S2 ...` (or `smiles` of `mapper_settings`) builds each
  string in 3D with UFF, puts its atoms in the element order of the first input, writes it as
  `smiles_K.xyz` and minimizes it like any input; a restart builds the same structures. Refused
  with `-remap`, `-single_points`, `-merge`, plain variables, and a method between minima with a
  SMILES among two or more inputs.
- Free energies of the nodes at `temperature_K`, `pressure_Pa` and `concentration_molL` (the last
  two new); a dissociation channel is the sum of its fragments. `kinetics_pressure` and
  `kinetics_concentration` set the standard state of the kinetics.
- `queue_energy` (`mapper_settings`): `electronic`, the default, ranks the minima of the search by
  their electronic energies as up to 2.3.0, and `priority=kinetics` takes Eyring's rates of them
  unless `kinetics_rate_theory` names a theory; `free` uses the free energies where the vibrations
  are known. The kinetics at the end and the report use the free energies either way.
- The rate theory `auto` (`kinetics_rate_theory`): free energies from the wavenumbers of the nodes,
  the electronic energy where a node has none.
- `kinetics_model` for `priority=kinetics` and the kinetics at the end: `canonical` (the default,
  unchanged), `egme` (the energy-grained master equation with collisions at `pressure_Pa`:
  `kinetics_collision_model`, `kinetics_energy_transfer`, `kinetics_collision_frequency` or
  `kinetics_bath` with `kinetics_lennard_jones`, `kinetics_egme_grain`, `kinetics_egme_above`) and
  `two_grain` (hot intermediates: `kinetics_cooling_rate`, `kinetics_hot_threshold`). The solvers
  run on the grains (`rcmc` contracts them) and the scores are summed onto the minima;
  `legacy_rcmc` is refused with grains. `run_kinetics --priority` ranks grained models too.
- Lists of kinetic conditions (`kinetics_temperature`, `kinetics_time`, `kinetics_rate_theory`,
  `kinetics_score`): with `priority=kinetics` job k takes condition k mod n; with `kinetics=on`
  every combination is computed at the end (`kinetics/condition_k`), and the report shows the
  yields side by side with a selector.
- `crossing_descend` (`mapper_settings`): `on`, the default, runs a meta-IRC down from every
  crossing point; `off` keeps the crossing point without it, as `run_automecp` does without
  `step3_settings`.
- `afir_symmetry_break` (`mapper_settings`, and the top level of `run_autots`): with `on`, or a
  displacement in Angstrom, the start of a push from a structure with a point group (within 1e-2
  Bohr) is displaced by 0.01 Angstrom (RMS per atom, no rigid motions), so that a push along a
  symmetric direction can leave the symmetry. Off by default: from linear HCN it finds HNC, but on
  the LJ7 cluster of the quick start it found fewer minima over six seeds (2.7 against 4.2 on
  average with `tabu`). The displaced copy is never stored as a stationary point.
- `extended_pushes` (`mapper_settings`; experimental, off by default): further tasks of `afir_ts`
  that push, by the artificial forces of `-af`, the dihedral of every rotatable bond both ways,
  every pyramidal centre of three neighbours through its plane, and every bent angle towards the
  line (`on`, or `dihedral`, `oop`, `angle`); `extended_gamma_kJmol` (the gamma of the pairs by
  default), `extended_multiplicity` (3), `extended_oop_min_deg` (10), `extended_angle_max_deg`
  (170). Molecules only. With GFN-FF it finds the inversion of ammonia (17.80 kJ/mol) and the
  torsion of ethane (11.15 kJ/mol) from their minima.
- The options `-af`, `-pull` and `-orient` are shared by the steps of `run_mapper` and `run_autots`
  (`artificial_force`, `pulling_force`, `orientation_bias`).
- Command names may be written with a hyphen (`mopt run-bde`); the Python package installs
  `run-kinetics`, `run-biasopt`, `run-bde` and `run-descriptors` besides the names with `_`.

#### Reaction-network report (`run_mapper`)

- A section "Network analysis", computed by mopt-rs when the page is written: transition path
  theory (committors, reactive and net flux, `k_AB` and `k_BA`, selectivity by species, pathways,
  the most probable reactive paths with their energetic span, TDTS and TDI), the populations of
  the ends at a time and the degrees of rate control there, the slowest relaxations with PCCA+
  sets, and the merge trees of the minima by transition-state energy and by barrier. The page
  computes the same for any start, end, temperature and energy axis typed in;
  `window.moptReport.checkKinetics()` recomputes the default and returns the largest differences
  from mopt-rs. The numbers of the mapper itself are unchanged.
- Transition path theory between chemical species: the conformers of every species (SMILES) are
  lumped at equilibrium among themselves, a link is named by its lowest transition state; tables,
  JSON `species_tpt`, and the page for any start and end. Every pathway and path, of minima or of
  species, has an energy profile with its TDTS and TDI; a species is shown by its most stable
  conformer (SMILES and the 3D picture of its lowest minimum), also in the selectivity and the
  gallery.
- Maps by classical scaling, PCA, t-SNE, UMAP and GTM (computed in Rust up to `maps_most`
  structures), an energy axis selector (electronic or free), a colour bar (energy, top, barrier
  clusters with a slider, PCCA+ sets, committor), labels pushed apart in the map, the graph and the
  circle (up to 150 minima), and a gallery of the structures of every species.
- New `-report_opt` keys: `analysis`, `maps`, `maps_most`, `seed`, `analysis_most`, `drc_most`,
  `tpt_time`, `tpt_paths`, `tpt_start`, `tpt_end`, `pcca_sets`. At 300 minima the page grows by
  0.13 MB and takes 3 s longer (the maps); `analysis=off maps=none` leaves both out but the 59 KB
  script.

#### Descriptors and `run_descriptors`

- New command `run_descriptors` (the calculator options of `optmain`) and `-descriptors` of
  `optmain` (the final structure) and `freqmain` (every input): electronic descriptors from the
  orbitals and energies of any calculator that gives them. HOMO, LUMO and gap; Mulliken and
  Loewdin charges; Mayer and Wiberg bond orders; vertical IP and EA from the N-1 and N+1 single
  points, chemical potential, hardness, electrophilicity; condensed Fukui functions and the dual
  descriptor; EEQ-BC charges with g-xTB (no SCF). Files `descriptors_global.csv`,
  `descriptors_atoms.csv`, `descriptors_bonds.csv`, `descriptors_missing.txt`; a quantity the
  calculator cannot give is left out with its reason and the rest is computed.
- New workspace crate `mopt-descriptors` (depends on `libm` only, builds for WebAssembly):
  descriptors written once over a scalar type, so that mopt-rs gets exact gradients and Hessians
  of them. Geometry of rings (Cremer-Pople mean plane, planarity, HOMA with its EN/GEO parts,
  Julg's and Bird's indices, bond length alternation, Cremer-Pople Q, theta, phi_2, torsions and
  angles of substituents and biaryls, pi stacking, CH-pi, cation-pi, metal-ring contacts, POAV1,
  the solvent-accessible area of each ring face); sterics (cone angle, solid cone angle and G,
  percent buried volume, Sterimol L/B1/B5, each with a smooth version that converges to the sharp
  definition); electronic formulas (populations and spin populations, Mayer and Wiberg bond
  orders, delocalization indices, I_ring, MCI, AV1245, AVmin, PDI, FLU, dipole, quadrupole,
  potential at the nuclei, conceptual DFT) with one-electron integrals over spherical Gaussians.
  A registry of every descriptor (inputs, unit, smoothness, derivatives, parameters, source) is
  printed by `run_descriptors -desc list` and is the page `descriptor_catalogue.md`.
- Descriptors of the molecule as a whole, about 530 values: 332 from the structure
  (`constitutional`, `topological`, `autocorrelation`, `bcut`, `shape`, `morse`, `rdf`) and 198
  electronic ones (`electronic-autocorrelation`, `electronic-bcut`, `electronic-morse`, `cpsa`,
  `charge-statistics`, `reactivity`). The graph ones use the molecular graph of the perception and
  have no gradients; shape, MoRSE and RDF have exact gradients; the electronic ones of the charges
  and orbital energies are differentiated by central differences. Components a structure does not
  define are left out with a note. `-desc all` on testosterone (49 atoms, g-xTB) took 2.8 s
  against 0.5 s without `-desc` (test build).
- `run_descriptors -desc` (names, classes, `geometry`, `sterics`, `electronic`, `all`, `list`) with
  `-desc_rings`, `-desc_on`, `-desc_sterimol`, `-desc_param`, `-desc_gradients` and `-flu_ref`;
  files `descriptors_extended.csv`, `descriptors_extended.json`, `descriptors_gradients.csv`.
  Without `-desc` the output is unchanged.
- Bias expressions (`-ubias`, `-uc`, collective variables, `run_biasopt`): every scalar geometric
  and steric descriptor is a function by its name, with atom groups as lists (`homa([1-6])`,
  `cone_angle(1, 2, [2-14])`), and so are `radius_of_gyration`, `npr1`, `npr2` and `asphericity`;
  derivatives are exact. Measured as bias terms (a metal and a ligand of 15 atoms, test build):
  `cone_angle` and `homa` below 1 ms, `buried_volume` 0.72 s for the gradient and 27.9 s with the
  Hessian.
- AV1245 and AVmin as in their papers: 1000 times the four-centre MCI of the atoms 1, 2, 4, 5
  divided by 3, for rings of six atoms or more (benzene: 16.6 with g-xTB, 13.8 with
  HF/def2-SVP).
- `run_descriptors` takes a Molden or fchk file as its input, with `-wfn_minus` and `-wfn_plus`
  for the ions: no calculator is run, the overlap comes from the basis of the file, and the
  electrons of the neutral atoms from the file (otherwise the charges are refused with the
  reason). IP, EA and the descriptors made of them need fchk files; no gradients from files.
- ASE calculators take `-calc_opt orbital_reader=molden:PATTERN|fchk:PATTERN|module:function`,
  so that every calculation hands its orbitals over and `-desc_gradients` works with the orbitals
  of any program.
- Readers of the files of other programs (in `mopt-descriptors`, written from the published
  format descriptions; no new dependency): Gaussian and ORCA outputs (structures, energies, modes
  with IR intensities and Raman activities, NMR shieldings, charges, orbital energies), ORCA
  `.hess`, xtb `g98.out` and `hessian`, VASP POSCAR, CONTCAR and OUTCAR, cube, CHGCAR and LOCPOT
  grids, AIM wavefunctions (`.wfn`, `.wfx`); Molden and fchk files also with Cartesian functions,
  the `[INT]` intensities of Molden, and the nuclear charges, energy, charge and multiplicity of
  fchk. The normal modes of a file with a Hessian alone are computed with translations and
  rotations projected out.
- `freqmain -ih` reads xtb's `hessian` file (thermochemistry from the Hessian of another program).
- The Python bridge passes `reference_electrons` with the orbitals (PySCF: the effective nuclear
  charges); `Psi4Engine` hands out its orbitals (not tested: no Psi4 in the test environment).
- Validation: the formulas and integrals give PySCF's numbers (largest differences 1e-13), from
  PySCF's Molden files to 1.3e-13 and from fchk files to 2.1e-8; g-xTB ranks like HF/def2-SVP
  over nine molecules (Spearman 0.885 for Loewdin charges, 0.949 for delocalization indices, 0.950
  for dipoles).

#### `moledit` and the WebAssembly module

- The page of `moledit` carries `mopt-chem` and `mopt-descriptors` as WebAssembly and computes in
  the browser (nothing is sent): atoms and groups placed by clicks with a palette, playback of
  frames (speed, back and forth), the edits of `mopt-chem` (replace, delete with H caps, insert,
  contract, resize, excise, ligand exchange) with a UFF clean-up and held atoms, the 182 fragments
  of `mopt-chem` as buttons by their ports, SMILES to 3D, and a descriptors panel (Crippen logP
  and counts, radius of gyration, principal moments, asphericity, kappa^2, van der Waals volume,
  SASA, per ring planarity, HOMA and Cremer-Pople puckering).
- Molden, fchk, wfn and wfx files in the page: orbitals and densities as isosurfaces (spinor parts
  from `<stem>_spinors.json`), normal modes listed and animated, charges as colours, the dipole as
  an arrow, Mayer bond orders, the density matrix by atom blocks, and a Walsh diagram over the
  frames of a Molden file.
- IGM (Lefebvre et al. 2017) and IGMH (Lu, Chen 2022): the command computes the grid in parallel
  and embeds it (`--igm igm|igmh`, `--fragments`, `--igm_spacing`, `--igm_margin`); the page shows
  the `dg_inter` and `dg_intra` surfaces coloured by sign(lambda_2) rho and computes new grids for
  other fragments.
- The free atoms of IGM and of the Hirshfeld weights of IGMH are mopt-rs's own fits to the
  spherically averaged Hartree-Fock densities of H to Xe (largest errors over the valence region
  1.1 % in the density, 3.0 % in its derivative); Slater's rules beyond Xe. `--igm_atoms slater`
  (and "Slater free atoms" in the page) takes the atoms of Slater's rules for every element, to
  compare with results made with them.
- Automatic fragments of IGM and IGMH: `--fragments auto|molecules|groups|atoms|LISTS` (default
  `auto`: the molecules of a structure of several, the rigid groups of a single molecule, with
  every hydrogen on its atom so that a donor O-H and its acceptor lie in different groups) and
  `--igm_density_cutoff auto|off|X` (auto: 0.1 a.u. where the fragments cut a covalent bond),
  which leaves the cut bonds out while hydrogen bonds and steric contacts stay (salicylaldehyde,
  the enol of malonaldehyde, 2-acetylphenol, 1,8-dimethylnaphthalene). The same choices in the
  page.
- Panels "Grids" (isosurfaces of cube, CHGCAR and LOCPOT files) and "Spectra": IR, Raman and NMR
  spectra drawn from the numbers of a file (mopt-rs computes no intensities or shieldings),
  Lorentzian or Gaussian lines, width and scale factor, CSV and SVG export; a click on an IR or
  Raman peak animates its mode, a click on an NMR peak highlights its atoms (equivalent atoms from
  the perceived graph; shifts from a typed reference shielding or one read from the output of the
  reference). Every format opens by drag-and-drop, the file chooser and `moledit FILE`.
- Charges computed by the command for the page: `--charges gxtb` (Mulliken charges of the built-in
  g-xTB, with its orbitals embedded so that the page shows orbitals and IGMH), `eeqbc`, `eeq`.
- Command-line actions with the functions of the page: `moledit smiles`, `moledit edit
  replace|delete|insert|contract|resize|excise|ligand`, `moledit relax`, `moledit descriptors`;
  a file may be given as `smiles:SMILES`.
- The background of the figure takes any colour (kept in the browser); ink, halo, carbon and the
  cell follow its lightness.
- New crate `mopt-wasm`: `mopt-chem` and `mopt-descriptors` as a WebAssembly module with a JSON
  interface (`mopt_alloc`, `mopt_free`, `mopt_call`; the module imports nothing).
  `tools/wasm/build.sh` builds it and stores it with the hash of its sources; a test fails when
  the sources changed and the module was not built again.

#### `mopt-chem`: SMILES, perception, 3D structures, UFF, edits

- New workspace crate `mopt-chem` (depends on `libm` only), re-exported as `mopt_rs::chem`:
  an OpenSMILES parser and writer; rings (SSSR), Kekule forms, aromaticity, implicit hydrogens,
  bond orders and charges from coordinates; 3D structures with R/S and E/Z kept, deterministic per
  seed; UFF (energy, analytic gradient, L-BFGS with frozen atoms) ported from mmff-rs 0.2.9 with
  RDKit's parameter table; the structure edits and the 182 fragments of mmff-rs; Crippen logP
  and counts. `io::smiles_input::system_from_smiles` gives a relaxed structure (charge from the
  formal charges, multiplicity 1 or 2).
- Checked against RDKit and mmff-rs: SMILES to 3D and back gives RDKit's string for all 349 of
  362 molecules whose configurations are given; UFF energies equal those of mmff-rs 0.2.9 on 38
  molecules (largest relative difference 1.2e-7); 14 edits give the molecules of mmff-rs; logP
  equals RDKit's on 350 of 362 molecules to 1e-6 (the other 12 are where RDKit widens a type
  beyond the table, and azulene). Provenance and the MIT and BSD-3-Clause texts are in
  `third_party/CHEMISTRY_LAYER.md`.

#### Built-in engines

- GFN2-xTB built in, `-os gfn2xtb` (H to Rn): energy, analytic gradient, Mulliken charges,
  atomic dipoles and quadrupoles, with the SCC of the built-in GFN1-xTB. The parameters are
  generated from xtb 6.7.1 and checked value by value against tblite's export. On 46 systems
  against tblite 0.8.0: energies within 3.3e-10 Hartree, gradients within 5.7e-10 Hartree/Bohr,
  charges within 6.5e-9 e. Not available: periodic cells, point charges, excited states,
  solvation, `-modelhess gfn2xtb`. `-xtb GFN2-xTB` still selects tblite.
- The analytic Hessian of the built-in GFN2-xTB is the default (`-calc_opt hessian=numerical` for
  central differences of the gradient), with the coupled-perturbed response of the shell charges
  and the atomic dipoles and quadrupoles: within 5e-10 Hartree/Bohr^2 of extrapolated differences
  of its own gradient and within 1.3e-8 of tblite's (harmonic wavenumbers within 4.1e-5 cm^-1).
  On one thread it is 34 to 110 times faster than the numerical Hessian (24 to 113 atoms; 113
  atoms: 11.4 s against 1051 s).
- The built-in g-xTB hands out its orbitals for R, U, RO and G (complex two-component spinors for
  G, with the natural orbitals of the charge density), in the q-vSZP basis of exactly their
  structure. Every evaluation keeps them, so analyses of the last structure need no second SCF.
  `freqmain -nro` and `-roet` work with `rgxtb`, `ugxtb` and `rogxtb` (`ggxtb` is refused there,
  with the reason).
- Molden files are written and read (`[Atoms]`, `[GTO]`, `[5D7F]`, `[MO]`, `[FREQ]`, `[FR-COORD]`,
  `[FR-NORM-COORD]`). Where the calculator hands out orbitals in a Gaussian basis (the built-in
  g-xTB), the Molden file of a vibrational analysis also holds the orbitals of the structure of the
  Hessian, with a hash of that structure in `[Title]`; for G the spinors go to
  `<stem>_spinors.json`. The page of `run_autots` animates the imaginary mode from the Molden file
  and lists the other modes to choose from.
- Hessians are reused by calculator, state and coordinates (within 1e-9 Bohr): `optmain -freq`
  takes the final Hessian of a search with exact Hessians instead of computing it again;
  `run_autots` and `run_mapper` keep one cache per run (`hessian_cache.bin` in the run directory),
  from step 3 to step 4 and from the check of a transition state to the start of its IRC. Not with
  `-es_follow` or `-stability N`. `optmain -fc 1 -freq` with GFN-FF: one Hessian fewer, and the
  modes, thermochemistry and Molden file identical to the bit.

#### Bias potentials

- Experimental: artificial forces on coordinates, `-af`. The term `alpha s` on a coordinate `s`
  of choice: the weighted mean distance of AFIR (with its exponent, a smooth cutoff, all periodic
  images), the distance of two centroids or atoms, a coordination number, an angle, the turn of a
  dihedral, and the out-of-plane angle and height of a centre. For the coordinates that are not
  distances `gamma` is the height of the barrier the force just removes
  (`alpha = (pi/2) gamma / span`; `n gamma / 2` for a torsion). Also a force towards a target
  value (`target=`), walls, several components in one bias with `norm=`, and a force per pair of
  elements (`calib=uff`). The help says the option is experimental and a run warns once in its
  log. With GFN-FF the ethane torsion with `gamma=2B` and `target=-120` ends at -120.0 degrees in
  the next well.
- Experimental: orientation terms, `-orient` (`cone` keeps the direction of an approach within an
  angle of an axis of atoms, `axis` keeps a group on a line).
- `-pull F A B`: a constant pulling force in nN between two atoms or the centroids of two groups.
  `-lmefp` and `-lmefpv2` stay; the documentation gives the correspondence.
- `-af`, `-pull` and `-orient` are taken wherever the other bias options are: `optmain` and the
  commands built on it, `nebmain`, `ieipmain`, `mdmain`, the step blocks of `run_autots` and
  `run_mapper`, `-bias_derivatives`, `run_biasopt` and `Optimizer.add_bias` in Python. `-ma` is
  unchanged (tested bit for bit against 2.3.0).

#### Model surfaces of two variables

- New objectives of plain variables (`-os NAME`): `leps` and `leps_ho` (models I and II of
  Jonsson, Mills, Jacobsen 1998, appendix A, constants checked against it), `beale`, `branin`,
  `six_hump_camel`, `goldstein_price`, `rastrigin` (any number of variables), and `gauss_wells`
  (Gaussian wells placed by the user, `wells=CX,CY,DEPTH,WIDTH[,WIDTH_Y];...`, with an optional
  confining paraboloid `confine=K`). Their stationary points are located from grids by Newton's
  method and tested with their indices.

#### `run_bde`

- New command `run_bde`: De, D0, dH(T) and dG(T) of every bond, or of the bonds named with
  `-bonds i-j`, homolytic and, with `-heterolytic`, heterolytic. The molecule and every fragment
  are optimized and analysed once; cuts that give the same pair of species are one line; ring
  bonds are left out; a molecule of several parts is refused. Writes `bde.csv`, `species.csv` and
  `bde_report.html`.
- A cleavage is the pair of fragment charges: a charged molecule has its charge on either
  fragment. A cleavage that would leave a fragment with fewer than no electrons is left out with a
  note.
- `-fragment_spin ground` (the default: from the lowest spin up by two unpaired electrons while
  the energy of the optimized fragment goes down, the ground states a dissociation energy is
  defined with) or `lowest` (a singlet or a doublet; about half the cost, the same for the
  radicals of single bonds). With g-xTB, dH at 298 K: O2 116.3 kcal/mol (235.5 with `lowest`;
  119 measured), N2 214.8 (359.9; 226), the C=C bond of ethylene 152.6 (172.5; 174: g-xTB puts
  triplet CH2 about 11 kcal/mol too low).
- A species that ends at a saddle point is displaced along its imaginary mode (0.1, 0.3 and 0.5
  Angstrom) and optimized again with tight criteria and mode kill.
- Options that name atoms of the molecule (constraints, bias potentials, ONIOM layers) are
  refused, since the fragments number their atoms otherwise; the state of the molecule takes
  `-spin`, `-unpaired` or the line of the file.

#### `run_biasopt`

- The objectives and bias potentials of `run_biasopt` can use `-af`, `-pull`, `-orient` and the
  descriptor functions of the expressions (see above); the command may be called `run-biasopt`.

#### Python

- `mopt_rs.chem`: the chemistry layer from Python (the operations of the `moledit` page,
  through the new `mopt_rs._core.chem_call` with a JSON request): `from_smiles`, `perceive`,
  `to_smiles`, `uff_energy`, `relax`, `edit`, `fragments`, `graph_descriptors`,
  `geometry_descriptors`, `descriptor` (one descriptor of `mopt-descriptors` by its name),
  `read_file` (the outputs of other programs), `read_wavefunction`, `modes_from_hessian`,
  `spectrum`, and `call` for any operation; a `Structure` carries the molecule, the coordinates
  (Angstrom) and the UFF energy, and writes itself as xyz.
- `mopt_rs.bde.bond_dissociation_energies` and `mopt_rs.descriptors.descriptors` run `run_bde`
  and `run_descriptors` and return their tables as objects (`BdeResult`, `DescriptorResult`);
  `read_bde_directory` and `read_descriptor_directory` read finished runs.

#### Documentation and quick start

- One page per settings file: `settings_mapper.md`, `settings_autots.md` and
  `settings_automecp.md` list every key (type, default, meaning, allowed values, where it acts,
  whether it is required), which blocks a file must have from 2.4.0, how the command line goes
  over the file, and minimal and full examples. Tests compare the tables with the keys the readers
  take and pass every example through the real readers.
- New pages: `descriptor_catalogue.md` (the registry table, kept equal to the crate by a test),
  `chemistry.md` (the chemistry layer and the WebAssembly module), `bde.md`, `descriptors.md`;
  `moledit.md` rewritten. New sections: "The built-in GFN2-xTB" in `calculators.md` (method,
  validation, analytic Hessian, cost), artificial forces, pulling force and orientation terms in
  `bias_potentials.md`, "Network analyses" in `mapper.md`, two sections on MECI searches in
  `migration_surfaces.md`, and the keys `climb`, `respace` and `curvature` of the growing string in
  `reaction_paths.md`.
- The quick start: HCN and HNC with six two-point methods of `run_autots`, minima joined pair by
  pair (C8H10), an entrance channel (NH3 + HCHO), inputs from SMILES, `run_automecp` with O2,
  surfaces of two variables, two spin states in one network (N2O and HNO with the built-in g-xTB),
  one molecule from SMILES to its bond energies, and the artificial forces on a dihedral and an
  out-of-plane angle (`-af`, `extended_pushes`, experimental: the torsion of ethane and the
  inversion of ammonia with the built-in g-xTB); `tests/quickstart_examples.rs` runs the fast
  ones as the page gives them.
- `mcp.md` lists every tool (41; `run_biasopt`, `run_bde`, `run_descriptors` and `moledit` were
  missing) and the built-in calculators with GFN2-xTB and the names of g-xTB.
- The README, the package descriptions, the command-line help, the MCP instructions and the index
  of the documentation describe what mopt-rs does. MultiOptPy is named in a section "Origins and
  compatibility", and the notes on its command lines moved from the quick start to
  `migration.md`.
- Some descriptions in the documentation were revised.

### Changed

- `run_mapper` with `-single_points` or `-remap`: a method named in the settings file is set aside
  with a note; one given with `-map_opt method=` is refused.
- `run_mapper`: the path that a two-point method ends with is a stage of its own in the job
  trajectories (the evaluations of a growing string come in the order they were computed).
- The growing string has two further settings for measurements, off by default: `respace`
  (spread the string again only when a segment differs from the mean by more than a share) and
  `curvature=surface`.
- Runs that reuse a Hessian with an SCF method that starts from the solution before (g-xTB,
  PySCF) can differ from 2.3.0 in the last digits (about 1e-10) where a Hessian was computed again
  before.
- The built-in g-xTB reports HOMO, LUMO and the Mulliken charges of every evaluation, and for U,
  RO and G `<S^2>` with the true overlap; the logs of `optmain`, `freqmain`, the IRC, the chains
  and MD print `<S**2>` whenever it changes by more than 5e-7. MD with g-xTB has the dipole of the
  atomic charges. No energy, gradient or Hessian changes.
- CCQN says in the log which saddle-region step it takes (mopt-rs's restricted-step P-RFO, the
  default, or RS-I-RFO), the solver of the uphill steps, cos(phi), the step length and the source
  of the axis, and at every change between the uphill and the saddle phase the lowest Hessian
  eigenvalue that decided it.
- MECI searches that converged before reach the same crossing points with other iteration counts
  (GFN0-xTB, `rsirfo_bfgs`: ozone S1/S2 55 -> 48, benzene S1/S2 69 -> 55, water and formaldehyde
  unchanged). MECP and MESX searches are the same to the last digit.
- `moledit`: the page is about 1.6 MB when empty (about 0.1 MB before), since it carries the
  WebAssembly module (1.4 MB as base64).

### Fixed

- Built-in g-xTB, second-order SCF (`scf=second_order`): where the Newton iteration does not
  converge (the 250-step limit, or a trust radius that collapses) and the orbital Hessian has
  flat modes (eigenvalues below the stability tolerance, 1e-5 Eh, in magnitude: near a
  symmetry the occupied orbitals break, such as the open pi shell of an almost linear
  molecule), the SCF holds those modes, relaxes the others and follows their valley to a
  stationary point, instead of failing with "second-order SCF did not converge in 250 Newton
  steps" (the N2O triplet at the end of an AFIR path of the quick-start example of two spin
  states, U; also near-linear N2O and G O2 at 2.4 Angstrom in scans). The SCF log says when
  this happened, also with `scf_log=quiet`. The state of the rescue is taken only where its
  orbital gradient is below the threshold of the Newton iteration; otherwise the SCF fails as
  before and the retries of the calculator (a fresh guess, the second-order method from the
  beginning) run as they did. SCFs that converged before are bit-identical (all 15935 SCFs of
  the library tests of g-xTB), and no threshold of the SCF was raised.
- MECI searches (`-mf opt_meci`, the MECI tasks of `run_mapper` with `states`) that stood still at
  the iteration limit now converge. The second direction of branching plane updating (Maeda,
  Ohno, Morokuma, J. Chem. Theory Comput. 2010, 6, 1538) is carried over from the structures
  before and gathered translations and rotations of the present structure, which went into the
  projected gradient where no step could remove them (on the three-atom model of
  `tests/cli_mapper_states.rs`: 226 iterations at 1.3e-4 Hartree/Bohr, 99.99 % of it a rotation).
  The direction is now taken without the rigid-body motions of the present structure, the
  convergence is judged on the gradient without them, and the quasi-Newton Hessian learns the
  curvature along that direction where its update skips it. All 22 tests of
  `cli_mapper_states` pass (21 before); 61 of its 64 MECI searches converge, the other three are
  ended on purpose by `crossing_parallel_stop`.
- Two roots that cross without a conical intersection are told from a cone by the check of the
  branching plane at the end of a search; the plane is then the difference gradient alone (as for
  crossings of different spin; Bearpark, Robb, Schlegel, Chem. Phys. Lett. 1994, 223, 269). Before,
  such a search ended above the lowest point of its seam (two wells of one atom: 0.34 to 0.63 Bohr
  off it). The analysis within the seam takes the same plane, and `seam.txt` says so.
- The MCP servers (`mopt mcp`, `python -m mopt_rs.mcp`) took every word of a `moledit` job as a
  file: the action (`smiles`, `edit`, `relax`, ...), the SMILES after `smiles` and the operation
  after `edit` were looked for in the root and the job was refused. These words now go to the
  command as they are; the files among the inputs are checked and copied as before.
- `run_autots -osp` is the file of the program paths of every step block and every run of
  `workflow`, as for `run_mapper`; it was read and not used.
- Step 2 of the workflows: a first path shorter than the spacing of step 2 (0.5 Angstrom) gets its
  `images` evenly along it; it gave two images and ended the run with a configuration error.
- `run_automecp` with a triplet input and `-state2 0 1` no longer stops with the singlet given
  twice (the first state is that of the input file).
- The help of `-map_opt` no longer says that `addf` is the default method of plain variables, that
  NEB relaxes the paths without `step2_settings`, or that `--use_rcmc` solves with `propagate` (it
  selects `rcmc` unless `kinetics_solver` names another).
- The canonical SMILES writer of mopt-rs could pair an atom twice in odd rings of atoms that lack
  a bond (cyclopentadienide, tropylium) and underflow a counter (a panic in test builds, a wrapped
  count in release builds).

## [2.3.0] - 2026-12-05

### Note

- **This release does not follow Semantic Versioning.** It removes user-visible features but
  keeps the minor version. Treat the removal as breaking.

### Removed

- Some features were removed, together with their tests and documentation.
- The MultiOptPy feature-coverage inventory, its mapping and report generator, the generated
  coverage page, and the test that checked the mapping.

### Fixed

- `run_mapper`: a run killed between writing the log of a job and writing the network file no
  longer loses that job's block from `mopt.log`, and a restart no longer writes a block twice.
  The blocks are written before the network file; a restart removes the blocks of the jobs the
  network does not have.

## [2.3.0-alpha.2] - 2026-12-05

### Fixed

- `run_mapper`: a run killed between writing the log of a job and writing the network file no
  longer loses that job's block from `mopt.log`, and a restart no longer writes a block twice.
  The blocks are written before the network file; a restart removes the blocks of the jobs the
  network does not have.

## [2.3.0-alpha.1] - 2026-12-04

### Removed

- The MultiOptPy feature-coverage inventory, its mapping and report generator, the generated
  coverage page, and the test that checked the mapping.

## [2.3.0-alpha.0] - 2026-12-03

### Note

- **This release does not follow Semantic Versioning.** It removes user-visible features but
  keeps the minor version. Treat the removal as breaking.

### Removed

- Some features were removed, together with their tests and documentation.

## [2.2.2] - 2026-12-02

### Changed

- The block Hessian updates of the optimizers (`rsirfo_block_fsb`, the default of minimizations, and
  `rsirfo_block_bofill`, that of saddle-point searches, and every other method with a `block_` update)
  impose one secant pair, as MultiOptPy's do in effect, instead of the latest four: on the 48 starts of
  MultiOptPy's test set with GFN2-xTB 4205 iterations against 5398 (MultiOptPy 5234); on 72 saddle
  searches of twelve reactions with g-xTB (started just after the start of their AFIR paths) 55 found
  against 44; in periodic cells 154 of 180 against
  152 with fewer iterations, and 64 of 90 against 57 with the cell moving. `:pairs4` gives the update of
  2.2.1. The chains of `nebmain` keep four pairs.
- `run_biasopt` with `"free_energy": true`: every stationary point keeps the symmetry number, the kind
  of rotor, and the number of vibrations of its first evaluation, so that its free energy does not
  jump where a bias changes its point group (the bipyramid of the quick start goes from D5h to C2v:
  a step of `k T ln 5`) or a soft vibration crosses `-freq_lowest`. Where an evaluation finds others,
  the run goes on and says so once per stationary point (log and `biasopt_trials.csv`); `-nosymm`
  makes every structure C1 as before.
- `run_biasopt`: `free_energy_third_derivatives` is `"auto"` by default: the third derivatives of the
  surface enter the derivative of a free energy wherever the calculator has them analytically (the
  built-in g-xTB, `gxtb_rs`, `lj`, an ASE calculator with them), and are left out with a note where
  it has none. `true` still refuses a calculator without them, `false` leaves them out.
- `run_biasopt` warns when populations of the solver `rcmc` enter an objective, an inequality, or a
  target: a snapshot after the last step of the contraction, they jump where a reference time crosses
  `kinetics.time`; `expm` is smooth, `propagate` to within its tolerance.

### Added

- `moledit`: a viewer and editor of molecular structures as one page for the browser (no network,
  no other program). Atoms are chosen by clicks; two set a distance or replace the side of the second
  by one of the 127 one-port groups of mmff-rs 0.2.9, three an angle, four a dihedral (moving a
  fragment or an atom); one changes its element or takes hydrogens up to its usual valence; atoms
  are deleted, every change undone, and the structure saved as XYZ (a cell kept). The page follows
  molecule_editor; `docs/source/moledit.md`.
- The report of `run_mapper`: the section "Lowest-barrier path" shows the structures of the minima and
  transition states of a path as a strip (with their energies above the start, each laid on the one
  before it), draws its energy profile (a level diagram with the structures, saved as SVG, PNG, CSV,
  and xyz), and lists further paths between two minima: any other way, through other species, or
  with another highest point.
- The energy profile of the species in the report of `run_mapper`: the minima grouped by their SMILES
  strings, every species as its most stable structure and every two joined by the lowest transition
  state between conformers of them. Between two species (or along a route of species) the page draws
  the level diagram with the structures, lists alternative profiles, says how high the changes of
  conformers are that the profile leaves out, and saves it as SVG, PNG, CSV and xyz. The run directory
  has the same network as `species.csv` and `species_ts.csv`.
- The sizes of the block (multi-secant) Hessian updates are options of the method name:
  `rsirfo_block_fsb:pairs2:window12:independence0.5` (pairs imposed at once, latest pairs kept, the
  sine of the smallest angle between their steps) and `:unscaled`, for every method that takes a
  block update (window 8, independence 0.1 by default).
- Kinetics of chosen paths in the report of `run_mapper`: the rate constant matrix contraction of the
  network of the lowest paths from one or several starts (with their shares) to one or several ends,
  of minima or of species, at a temperature and a time: the kinetic branching ratio of the ends (the
  share that reaches each first when they absorb), the populations at the time with and without the
  ends absorbing, and the populations against time.
- The tables of the minima and of the transition states of the report are folded, as the jobs are,
  when they have more than 60 rows.
- The focus view takes any number of steps, "All steps", and a number of nodes to draw (it had at
  most 6 steps and 160 nodes); the figure grows with them and scrolls.

### Fixed

- An LQA step of the IRC (and the predictor of HPC) could be longer than the step size without limit: the
  length of the path was summed in equal parts of its parameter, and where the gradient is small
  (next to a converged transition state, at the end of a ridge) a mode of negative curvature grows
  by orders of magnitude within one part. A step of 0.4 amu^(1/2) Bohr came out as 8.5 for a gradient of
  1e-7 and a mode of 800i cm^-1, and as 1e14 for 1e-8; a transition state of a Co hydroformylation
  network gave points 3.3 Bohr away. The structures fell apart or were not finite, and the job of
  `run_mapper` ended with "second-order SCF did not converge" or "contains non-finite values". A step now
  ends where it is as long as the step size; steps that came out right are unchanged to the bit.
- `run_mapper`: a point of an IRC that cannot be computed ends that side of the IRC at its last point
  (minimized from there, with a warning) instead of failing the job and losing the transition states it
  had found. `ircmain` and `run_autots` end with the error as before.
- The built-in g-xTB: an SCF that does not converge from the solution of the structure before is started
  anew, and then with the second-order method from the beginning, before the calculation fails. One
  that converges is the one it was.
- `jobs/index.html` of `run_mapper`, the page the report links to: the states of the jobs were lost
  whenever another job started (the index was written without the network), and every job stayed
  "running or not told yet". The index now has the state of every job at every write: running with its
  stage, points and minutes, ended and waiting for the jobs chosen with it, done, failed with its
  reason, or interrupted (also when the run ends by an error); while a job runs, the page is loaded
  again every 30 seconds.
- The report of `run_mapper`: "Play the path" and "Download the path" joined the structures of two jobs
  by matching atoms of one element by nearness from the order of their numbers, which kept wrong
  assignments. Where a minimum was numbered differently (equivalent atoms, whole molecules that
  had changed places) atoms crossed each other in the frames that join the pieces, and molecules seemed to
  fall apart. Atoms are now matched by element and bonds, molecules as units, from 25 orientations
  (on an example four of these joins went from RMSD 1.8 to 0.0, 1.5 to 0.3 and 1.6 to 0.2 Angstrom;
  the joining frames of the first are gone), and the frames between two structures turn and move the
  molecules as units instead of every atom on a straight line.
- The derivative of a Gibbs free energy in the constants of the bias (`run_biasopt` with
  `"free_energy": true`, `optmain -bias_derivatives`) with `-freq_bav molecule`: the bound of the
  free rotor of Grimme's entropy is the mean moment of inertia of the molecule and moves with the
  structure, which the derivative held fixed. It now follows it, exactly (from the response of the
  structure, as the rotation does). The global bound, the default, is unchanged.

## [2.2.1] - 2026-12-01

### Fixed

- The built-in g-xTB computes other atoms than those of the first structure of a run, as the other
  built-in engines do. Up to 2.2.0 it refused them, so that `run_mapper` ended with a configuration
  error as soon as an end of a reaction fell apart into molecules (their energies are those of the
  molecules alone). Where the settings name atoms of the first structure (`eeqbc_fragments`,
  `eeqbc_fragment_charges`, `spin_texture`) they are still refused, with that reason.
- `run_mapper`: a fragment of a dissociation channel that cannot be calculated (an open shell with
  `rgxtb`, say) leaves that channel out, with a warning, and the run goes on; it ended the run.
- The response of the last Hessian of g-xTB starts the next one only for the same elements.
- Optimizations of separated molecules with RS-I-RFO pressed their bonds together (H2 to 0.40
  Angstrom) and raised the energy by up to 128 kcal/mol in a step; see the two changes of RS-I-RFO
  below.

### Changed

- RS-I-RFO (`rsirfo_`, `crsirfo_`, `mf_rsirfo_`) takes a step back after which the energy rose by much
  more than its quadratic model allows (in a search for a saddle point: by more than twice the climb
  that the model foresaw): it goes back to the structure before, updates the Hessian with the step,
  and makes a shorter one. `:noreject` keeps every step, as up to 2.2.0 and in MultiOptPy
  (docs/source/optimization.md).
- RS-I-RFO (`rsirfo_`, `crsirfo_`) in Cartesian coordinates makes its steps and Hessian updates in the
  frames of the molecules where a structure has several: a molecule is turned without changing its
  bonds, and its rotation does not enter the update as a change of the forces within it. The weight
  of this falls to zero where molecules join or fall apart, so that nothing jumps there; a single
  molecule takes the steps of 2.2.0 until one is taken back. `:fixedframe` is the frame of space of
  2.2.0. On 34 runs with MultiOptPy's test structures both changes take 6092 iterations against 6940,
  on eight structures of separated molecules 742 against 1726, on 21 saddle searches with exact
  Hessians 1823 against 3039 with 3 against 10 not converged (docs/source/benchmarks.md, also for a
  case that became slower).
- The log of a run with the built-in g-xTB is quiet: an SCF that went as usual has no line, the
  first Hessian and the first third derivatives of a reference one line each (`-calc_opt
  scf_log=all` brings the line for every SCF back). In a long run most of `mopt.log` was these.

## [2.2.0] - 2026-12-01

### Added

- `CHANGELOG.md` (this file), also a page of the documentation (`changelog`).
- The ONIOM page of the documentation has a section "The options in full" with the complete
  text of `-oniom`, `-oniom_middle`, and every key of `-oniom_opt`.

- API reference in the documentation (page `api`): the Python package `mopt_rs` by
  `sphinx-autoapi`, read from the sources and the stub of the compiled module without
  importing them, and the Rust library by rustdoc, published under `rust/` of the site.
- Calculators can hand notes to the log of a run that are no warnings (`Calculator::take_notes`,
  `Observer::on_note`; every wrapper forwards them). `single_point` of the MCP server returns
  them as `notes` next to `warnings`, and the Python interface attaches them to its
  evaluations (`Evaluation.notes`).
- `-opt ccqn` works by itself: a search for a saddle point (`-order 1` is understood) along the
  lowest mode of the Hessian at the start, for which an exact Hessian is computed where the
  calculator has an analytic one and the lowest modes are refined from gradients elsewhere.
  `-ccqn_bonds` and `-ccqn_product` name another axis as before; Python: `methods=["ccqn"]`
  without `ccqn_bonds`, `ccqn_product_bohr`, or `ccqn_direction`.
- `-opt list` (every command with `-opt`): prints the optimization methods there are, read
  from the method registry (quasi-Newton families, Hessian updates, methods found by name,
  enhancers), and exits.
- `run_biasopt` (page `bias_optimization`; Python: `mopt_rs.bias_opt`): the constants of bias
  potentials as parameters of a model of stationary points, in stages that each run on their
  own. `learn` fits the parameters of every chemical species to its reference values
  (`species_parameters.csv`); `optimize` minimizes an objective that the user writes as an
  expression of the energies of the stationary points with and without the bias, geometric
  measures, and populations of their kinetic network (a barrier, a selectivity ratio) inside
  the ranges of the parameters, kept by logarithmic barrier functions, and inequalities;
  `match` ranks the species of a table by their Euclidean, Manhattan, or Frobenius distance
  from a set of parameters. Parameters are placeholders `{name}` or `{factor*name}` in the
  bias options, so that a constant moves alone or several move as a group. Every derivative
  is exact; steps are Newton steps where the objective has its exact Hessian.
  A run shows itself as it goes: `biasopt_report.html` (charts of the objective, the
  parameters, and the quantities), the history, every trial, and the stationary points as
  frames of `path_<name>.xyz` are written at every accepted point.
  With `"free_energy": true` the Gibbs free energies `G_<name>` of the stationary points
  are quantities as well (the thermochemistry of `-freq`), with the derivative of their
  vibrational and rotational parts (`vib::thermal_response`); the page `bias_optimization`
  has the derivations of every formula. The part of that derivative that needs third
  derivatives of the surface (the curvatures change as the structure moves) is off by
  default and on with `"free_energy_third_derivatives": true`: the bias options give theirs
  by automatic differentiation, and the calculator its analytic ones along the displacement
  patterns that are needed (`Calculator::cubic_contractions`, `Engine.cubic_contractions` in
  Python: the built-in g-xTB with all four references, the built-in `lj`, and `gxtb_rs`
  through its analytic directional cubic force constants; a calculator without them is
  refused, nothing is differenced).
- `-bias_derivatives` also writes the second derivatives of the energy in every pair of
  constants (`bias_second_derivatives.csv`: at the fixed structure, and of the energy with the
  bias of the optimized structure) and the derivatives of the curvatures
  (`bias_curvature_derivatives.csv`). `confsearch -bias_derivatives` writes the tables for
  every conformer (`bias_derivatives/EQ<k>/`); up to 2.1.1 it took the option and did nothing.
- `-ubias` takes named parameters: `-ubias "kc*(dist(1,2)-r1*ang)*(dist(2,3)-r2*ang)" kc=0.05
  r1=1.52 r2=1.09`. The arguments `name=value` after an expression are constants it reads by
  name, with exact derivatives of the energy in them, so that coupling terms (stretch-stretch,
  stretch-bend), anharmonic terms, and any other term a user writes can be differentiated by
  `-bias_derivatives` and fitted and optimized by `run_biasopt`.
- g-xTB 2.0.1 (preliminary) built into mopt-rs, `-os gxtb` (`rgxtb`, `ugxtb`, `rogxtb`, `ggxtb`):
  molecules of H to Lr with restricted, unrestricted, restricted open-shell and non-collinear
  (generalized) references; analytic gradients, Hessians, and third derivatives along displacement
  patterns for all of them, at 0 K and (R, U, G) with Fermi smearing. Energies of the official
  program to 3e-10 Hartree, gradients to 1e-9 Hartree/Bohr. `-freq`, searches with exact Hessians,
  and the derivatives of a free energy (`run_biasopt`, `-bias_derivatives`) use them.
  - The charges of the basis are size consistent by default (`-calc_opt eeqbc=switching`;
    `original` is the program's model, `fragment` keeps the charges of fragments).
  - Stability analysis of the SCF solutions of all four references, with the complex and
    non-collinear forms (`-stability N`, `-stability_external`, `-calc_opt
    scf_stability=off|first|report|follow`); the first solution of RO and G is analysed by default.
  - `ggxtb` gives the magnetization vectors of the atoms, starts from `spin_texture`, and with
    `spin_search=N` takes the lowest solution of several starting arrangements of the spins.
  - The coupled-perturbed equations of a Hessian and of the third derivatives start from the last
    Hessian where the structure is near; the derivatives of the charges need no Jacobian over all
    coordinates from 500 atoms on (`-calc_opt eeqbc_hessian=auto|stored|adjoint`), and the memory
    of a Hessian is estimated before it is made (`hessian_memory`).
  - The parameters are those of axtb 0.2.0 (`third_party/GXTB.md`).
- ASE profile `gxtb_rs`: g-xTB 2.0.1 of the package `gxtb-rs-python` (analytic gradient and
  Hessian), as `-os gxtb_rs`.
- Excited states of g-xTB through `gxtb-rs-python` (`-os gxtb_rs -es N`): TD-g-xTB (TDA and
  RPA; singlets and triplets of closed shells, unrestricted states of open shells) and
  MRSF-g-xTB (`-calc_opt td_method=mrsf`: `S0, S1, ...` and `T0, T1, ...` of one reference,
  for crossings with the ground state), with analytic gradients, the analytic Hessians of the
  package where it has them, `-es_follow`, and `excitations.txt`. The built-in g-xTB has no
  excited states.
- The ionic-core excited states of `gxtb-rs-python` (`-calc_opt td_method=extended-tda`,
  `extended-rpa`, `ionic`): TD-g-xTB in the augmented space of the ionic core and attachment to
  the frozen ion, with the analytic gradients and Hessians of the package.
- What `gxtb-rs-python` cannot do yet is asked of it and replaced only where it refuses, so that
  a newer package is used by itself (Hessians and gradients of more states, cells, k-points).
- Periodic cells with g-xTB through `gxtb-rs-python` (`-os gxtb_rs`): k-points
  (`-calc_opt kpts=2,2,2`), the Hessian of a cell with k-points from differences of the forces
  without losing the analytic one elsewhere, and excited states of the Gamma point of a cell.
  Energy, forces, stress, and the Hessian at the Gamma point worked already; they are tested and
  documented now. The built-in g-xTB has molecules only.
- A Python engine can tell the excitation energies of its states
  (`Engine.excitation_energies`), which a run on an excited state writes to `excitations.txt`.
- Expressions of plain variables can name them (`VariableExpression::parse_named`).
- `math::ad::Nested`: a dual number over another differentiable scalar, for third mixed
  derivatives (the derivative of a Hessian in a constant).
- Mapper report: the populations shown are those of the kinetics of the run (the kinetics at
  the end with `kinetics=on`, or the last choice of the kinetic priority with
  `priority=kinetics` / `--use_rcmc`, saved to `queue_populations.json`) instead of always
  Boltzmann. Every place names its source, the Boltzmann populations stay beside them, and
  the page warns when the kinetics is older than the network. New
  `-report_opt populations=auto|kinetics|queue|boltzmann` and `population_time=T`.
- Mapper job pages are built like the page of `run_autots`: a summary of the transition
  states with both barriers and the reaction energy, a level diagram, the energy of every
  stage with and without the bias potentials, the NEB bands, the animated imaginary mode of
  each transition state, the IRC energy against arc length, the new minima, and the table of
  points; `jobs/index.html` matches. `steps.csv` gains `biased_energy_hartree` (older runs
  still render), and `ts_modes.csv` / `ts_mode_TS<n>.xyz` hold the imaginary modes.
- Mapper network page: a searchable multi-select list of the species (SMILES clusters) that
  filters all figures, tables, and the species section; groups of connected stationary points
  and of connected species, shown one at a time or all; a Focus view (the neighbourhood of a
  minimum up to k steps, with a barrier threshold and the conformers collapsed per species);
  the state of the view in the address of the page ("Link to this view"). The Species select
  of 2.1.1 and the per-species disconnectivity graph and energy diagram are kept, and the
  Circle view has a row "Species in the figure" to show or hide each species.
- `rsirfo_<updater>:sella`: the trust radius of RS-I-RFO by the rule of Sella (Hermes et al.,
  J. Chem. Theory Comput. 2019, 15, 6536; 2022, 18, 6974): larger by 1.15 when the predicted
  and the actual change agree within 3.5 %, smaller when they disagree by more than a factor
  (100 for minima, 5 for saddle points), else kept; minimizations bound the length of the
  step, saddle searches the largest displacement of an atom (0.1 Angstrom at the start), and
  the outer trust radius applies only with `-tr`. An option; the default is the rule of
  2.1.1, unchanged. Measured on 16 test cases of MultiOptPy from 3 starts each (GFN2-xTB,
  Cartesian): 5270 iterations with it, against 5419 with the default and 5234 with MultiOptPy
  1.21.2; the transition state with exact Hessians takes 68 iterations against 106. It is
  not the default because explorations lose with it: the mapper on the LJ7 cluster finds 3
  transition states with the same 30 jobs where the default finds 5 to 7, and searches of
  crossings and in fixed periodic cells of the test suite do not reach their points (the
  tables are in `benchmarks`).
- `rsirfo_<updater>:davidson`: in saddle searches the lowest modes of the kept Hessian are
  refined from gradients at displaced structures before the first step and when the negative
  curvature is lost (Jacobi-Davidson with a multi-secant update, as in Sella: E. D. Hermes,
  K. Sargsyan, H. N. Najm, J. Zador, J. Chem. Theory Comput. 2019, 15, 6536; `opt::lowest_mode`).
  An option, not the default: on the one transition state measured with a model Hessian it
  cut 189 iterations to 37 over three starts but lost on two of the three.
- `rsirfo_ts_bfgs` (the TS-BFGS update for RS-I-RFO; measured worse than the default).
- `tools/bench/compare_mop.py`: mopt-rs against MultiOptPy 1.21.2 with the same calculator,
  case by case, with several starts per case, variants of the method, and gradient counts.

### Changed

- The derivatives in the constants of the bias potentials (`-bias_derivatives`,
  `mopt_rs._core.bias_constant_derivatives`) are exact: automatic differentiation over the
  positions and the constants together, and the closed form for AFIR. Up to 2.1.1 they were
  central differences of the terms built again with the constant moved by `1e-4` of its
  value. The column `step` of `bias_derivatives.csv` and the key `step` of the Python result
  are gone. A constant that the energy has no derivative in (the exponents of `-rpv2`, the
  multiplicity of `-kdac`, the constants of `-smp`, `-aerp`, `-metad`, `-nrp`) is named in
  the log with the reason and left out of the tables instead of being differenced; from
  Python it comes with `no_derivative`.

### Fixed

- Ctrl-C stops a run. The commands of the Python package took no notice of it while they were
  inside the compiled code (with a built-in calculator: until the run ended), and inside a
  calculator of Python it raised `KeyboardInterrupt` in the middle of a calculation, which a
  path search took for an image that failed and calculated again. Now a command runs on a
  thread of its own while the main thread waits for the signal; the first Ctrl-C stops every
  run of the command at its next safe point (exit code 3, `--restart RUN_DIR` continues), a
  second one ends the process at once. `KeyboardInterrupt` from a calculator or a callback of
  Python is an interruption (`MoptError::Interrupted`), not a failed calculation; the worker
  processes of `-parallel` leave Ctrl-C to the command; `run_cli`, `run_optmain`,
  `relax_band`, `run_confsearch`, and `run_etmain` raise `KeyboardInterrupt` after the run has
  stopped in order. The `mopt` binary handles Ctrl-C and `SIGTERM` the same way (crate
  `ctrlc`). A step of `run_autots` or `run_biasopt`, a sample of `orientsearch`, and a job of
  `run_mapper` that the user stopped is no longer counted as one that failed.
- Stop files: besides `STOP`, a run stops at `stop.txt` and `end.txt` (MultiOptPy's names) in
  its run directory, in lower case, upper case, or capitalized; only the mapper knew
  `stop.txt` before. A stop file written into the directory a command was started in stops
  every run of that command (the name of the run directory need not be looked up); such a
  file is left where it is and is not looked at by commands started later.
- A stop is seen inside an iteration as well: between the calculations of a Hessian by
  differences (built-in and of Python engines), between the images of a path, between the
  inputs of `freqmain`. Up to 2.1.1 the stop file was looked for once per iteration only.
- ONIOM with microiterations: where the IRC of `optmain` or `ircmain` ends with an error, the
  structure files it left hold the whole system (they held the core alone).
- `gpr_step` (the Gaussian-process correction of a step): its prior mean was the highest
  energy seen, so that in the directions the training points do not differ in the model had
  the gradient but far too little curvature; every corrected step ran to twice the base step
  and minimizations did not converge (0 of 33 in the test set). The prior mean is now the
  quadratic model of the base method and the process fits the residual. It stays an option:
  with it 5619 iterations against 5270 on the test set (both with `:sella`), better on some
  cases (56 against 516)
  and worse on others (1646 against 897).
- `etmain -et_charges A B` was refused ("takes two charges"): the option was declared with
  one value, so that only the default (two neutral molecules) could be used. It takes its two
  values now (`-et_charges 3 3` for two hexaaqua complexes).
- The help of `-opt` said "default: FIRE" and showed the default `FIRELARS` (MultiOptPy's).
  The methods used without `-opt` are `rsirfo_block_fsb` for a minimum and
  `rsirfo_block_bofill` for a saddle point, as the code always did; the help and the tables
  say so now.
- The log showed Hessian eigenvalues only in iterations with an applied quasi-Newton update.
  Every iteration of a method that keeps a Hessian now has a line that says what the Hessian
  is (updated, initial, model, exact, or not updated and why) followed by its eigenvalues; a
  method without a Hessian says so once. A failed eigenvalue decomposition is written to the
  log with its error, and RS-I-RFO reports when it falls back to the unit matrix or to a
  steepest-descent step instead of doing so silently.

### Known issues

- Searches for a conical intersection (`-mf opt_meci`, the MECI of `run_mapper`) can stand
  still short of their criteria and run to their iteration limit: the second direction of the
  branching plane is carried from structure to structure and can gain a rotation of the
  present structure, which leaves a rigid-body part in the projected gradient that no step
  removes. Three tests of `cli_mapper_states` (a model of two states without coupling) fail on
  the development machine for this reason, in 2.1.1 as well
  (`transition_states_and_conical_intersections_of_two_roots`,
  `followed_states_are_the_same_states_from_node_to_node`,
  `afir_on_the_gradient_projection_reaches_the_meci`). Taking the rotation out alone is no
  remedy (other searches then stop at a structure that is stationary for the carried direction
  only); it is left for a later version.
- PySCF 2.15 refuses a ddCOSMO solvent together with Cartesian basis functions
  (`-calc_opt apply=ddCOSMO mol.cart=True`: "Cartesian orbitals for mol and spherical orbitals
  for auxmol not supported"); PySCF 2.9 takes it. Either one alone works with both.

### Performance

- The journal of evaluations has a second format (`MOPTJRN2`): the texts, cells, and
  environments that come again are written once, a Hessian is kept as its upper triangle and
  read back bit for bit, the gradient of a request for the energy alone is not kept, and a
  restart looks the records up in a hash index. Half the size for runs with Hessians (n-decane
  with an exact Hessian in every iteration: 984 004 to 504 897 bytes; a band of 16 images:
  303 368 to 177 327). A journal of 2.1.1 is read and, where a run is continued on it,
  converted once. In `run_mapper` every job has a journal of its own, removed when the job is
  kept in the network file (`-map_opt journal=keep` keeps it): the journal of the LJ7 example
  takes 14 586 bytes instead of 10 011 486.
- The journal of evaluations (`evaluations.journal`) is forced to the disk at most every half
  second and when it is closed, instead of after every record. A record is still written to
  the file at once, so a stopped or killed run loses none; only the protection against a
  crash of the machine is delayed by up to half a second. With a fast calculator (tblite on a
  small molecule: 1 ms per evaluation) the forced write of about 4 ms per evaluation was most
  of the time of a run. `MOPT_JOURNAL_SYNC=always` restores the old behaviour.
- What a run writes in every iteration costs far less on a Windows disk, a network disk, or
  a Windows disk seen from WSL, where every opening of a file and every single write is a
  round trip. Measured with `optmain`, EMT through ASE (0.7 ms per calculation), the run
  directory on a Windows disk seen from WSL and the output sent to a file there: about 20 ms
  per iteration before, 2.0 ms now (0.8 ms on a Linux disk).
  - The files a run appends to (the trajectory, `energy_profile.csv`, the gradient profiles,
    `surface_components.csv`) are kept open while they grow, instead of being opened and
    closed for every line.
  - The lines of a message for standard output are written together (the 20 to 30 lines of
    an iteration were as many writes, which mattered with `optmain ... > out.log`).
  - The log file, the trajectory, and the profiles wait for up to 0.2 s where iterations
    follow each other faster than that; warnings and errors are written at once, and
    everything is written when the run ends. With a calculator that takes longer than 0.2 s
    per evaluation nothing changes. The look for a stop file waits likewise only where a look
    is slow (more than 0.1 ms: a network disk, a Windows disk seen from WSL); on a local disk
    a stop file is seen before the next evaluation, as always.
- tblite: one `tblite.interface.Calculator` is kept per set of atoms, state, and periodicity,
  and later structures only move its atoms. Up to 2.1.1 a Calculator was built, with all its
  settings, for every evaluation, also for each of the 6N displacements of a Hessian by finite
  differences. (With `setup` hooks of the user it is still built every time.)
- PySCF: the converged SCF object of the structure computed last is kept, so that what
  follows an evaluation at the same structure (orbitals, excited states, the test of
  stability, the characters of the states) no longer builds the molecule and converges the
  SCF a second time.
- ASE: the forces are asked before the energy. A calculator that computes only what it is
  asked for (programs run through files, such as Gaussian and ORCA) then runs once per
  structure; up to 2.1.1 it ran twice, for the energy alone and again for the forces.
  What mopt-rs adds to an evaluation of an ASE calculator is about 0.06 ms (ASE's EMT, which
  itself takes 0.57 ms for 4 atoms and 2.23 ms for 32: 0.63 ms and 2.30 ms through mopt-rs;
  `tools/bench/ase_overhead.py`).
- Built-in GFN1-xTB: an evaluation with a Hessian converges one SCC for the energy, the
  gradient, and the Hessian (the Hessian ran a second SCC of its own).
- Chains of images (`nebmain` and the searches built on it): an image that did not move since
  it was calculated is not calculated again. With fixed ends this saves two of the N
  calculations of every iteration. Bias potentials, constraints, and model Hessians are still
  applied anew in every iteration.

### Changed

- The help of `-oniom` and `-oniom_opt` (`optmain -h` and the commands built on it) names the
  options in a few lines and points to the ONIOM page of the documentation. The help of
  `-oniom_opt` was a single paragraph of 6,400 characters; its text is unchanged and now
  lives in the documentation.

## [2.1.1]

The state this changelog starts from. Earlier versions kept no changelog; what is known of
their changes is where the documentation says "up to 2.1.0" or "new in mopt-rs 2.1.1":

- New in 2.1.1: `-update_proj` (on by default), the translations and rotations taken out of a
  kept Hessian after every update.
- New in 2.1.1: the log shows one Hessian spectrum per iteration, that of the exact Hessian
  where there is one (up to 2.1.0 both spectra were written under the same heading).
