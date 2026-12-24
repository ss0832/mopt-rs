mopt-rs
=======

mopt-rs locates and characterizes the minima, saddle points and reaction paths of molecules
and periodic systems, maps reaction networks, and solves their kinetics. It is written in
Rust and runs as command-line programs, as a Python package, and as an MCP server; it also
accepts the command lines and settings files of MultiOptPy (:doc:`migration`).

The same documents are installed with the Python package (``python -m mopt_rs.docs``).

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   quickstart
   running
   python_workflows

.. toctree::
   :maxdepth: 2
   :caption: Surfaces

   calculators
   oniom
   excited_states
   bias_potentials
   bias_optimization
   model_ligands

.. toctree::
   :maxdepth: 2
   :caption: Optimizations and paths

   optimization
   coordinate_systems
   irc
   reaction_paths
   high_index_saddles

.. toctree::
   :maxdepth: 2
   :caption: Analyses, dynamics, and searches

   vibrations
   bde
   descriptors
   descriptor_catalogue
   molecular_dynamics
   searches

.. toctree::
   :maxdepth: 2
   :caption: Reaction networks and kinetics

   mapper
   mapper_design
   settings_mapper
   settings_autots
   settings_automecp
   kinetics
   electron_transfer
   energy_decomposition

.. toctree::
   :maxdepth: 2
   :caption: Interfaces

   cli_reference
   api
   mcp
   moledit
   chemistry

.. toctree::
   :maxdepth: 2
   :caption: Coming from MultiOptPy

   migration
   migration_optimizers
   migration_surfaces
   migration_paths
   migration_vibrations
   migration_workflows
   migration_safeguards

.. toctree::
   :maxdepth: 2
   :caption: Background

   architecture
   benchmarks
   kinetics_beyond_tst
   open_issues
   changelog
