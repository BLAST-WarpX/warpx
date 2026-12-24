.. _building-sunrise:

SUNRISE (ELI Beamlines)
=======================

The `SUNRISE cluster <https://www.eli-beams.eu/facility/computing-simulations/computer-cluster/>`__ is hosted at ELI Beamlines in Dolní Břežany, Czech Republic.
The facility lists 324 compute nodes with Intel Cascade Lake processors (24 CPU cores per node), 128 GB RAM per node, InfiniBand HDR and 1 PB of storage.

Introduction
------------

The batch system is :ref:`Slurm <install-hpc-batch>`.
Obtain access to the machine and a Slurm account from the facility before following this guide.
Use your user storage on the shared filesystem for the installation and adjust paths and data locations to your quota and local policies.

This guide describes a standalone CPU build of WarpX 26.12 in RZ geometry with MPI, OpenMP, double-precision fields and particles, FFT-based solvers, QED and openPMD with parallel HDF5.
The software module versions and dependency configuration below were used successfully on SUNRISE; the recipe is pinned to that release.
For other releases or configurations, consult the :ref:`general CMake options <install-build-options>` and verify the corresponding dependencies.
Python bindings, GPU builds and reduced precision configurations are not covered here.


.. _building-sunrise-preparation:

Preparation
-----------

Use a fresh shell on a login node.
The Git module may need the system HTTPS helper to access GitHub.
Clone the WarpX repository to obtain the machine scripts:

.. code-block:: bash

   (
       module purge
       module load GCC/12.1.0
       module load Git/2.41.0
       unset GIT_EXEC_PATH
       export PATH="/APPS/centos7/centos79/software/Core/Git/2.41.0/bin:/usr/libexec/git-core:$PATH"
       mkdir -p "$HOME/src"
       git clone https://github.com/BLAST-WarpX/warpx.git "$HOME/src/warpx"
   )

Copy the example profile into your home directory:

.. code-block:: bash

   cp "$HOME/src/warpx/Tools/machines/sunrise-eli/sunrise_warpx.profile.example" "$HOME/sunrise_warpx.profile"

.. dropdown:: Script Details
   :color: light
   :icon: info
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../../Tools/machines/sunrise-eli/sunrise_warpx.profile.example
      :language: bash

The profile uses GCC 12.1.0, OpenMPI 4.1.3, HDF5 1.12.0, FFTW 3.3.10 and OpenBLAS 0.3.31.
By default, the installation directory is ``$HOME/sw/sunrise``; set ``WARPX_SW_DIR`` to another user-local directory in the profile if necessary.
Source the profile in a dedicated shell or within a job, since it resets the module environment.

On SUNRISE, prepare the sources on a login node instead of relying on network access from compute nodes.
The script below downloads the tested CMake binary distribution (3.31.12), the FFTW archive, WarpX 26.12 and its pinned dependency sources:

.. code-block:: bash

   bash "$HOME/src/warpx/Tools/machines/sunrise-eli/prepare_sources.sh"

.. dropdown:: Script Details
   :color: light
   :icon: info
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../../Tools/machines/sunrise-eli/prepare_sources.sh
      :language: bash

The module for FFTW 3.3.10 provides double-precision libraries.
AMReX 26.12 also requires single-precision FFTW libraries for this build.
The dependency script builds the missing FFTW libraries locally, without changing the system installation, and installs BLAS++ and LAPACK++ for RZ PSATD using the OpenBLAS module.
It is invoked by the compilation batch script.

.. dropdown:: Dependency Installation
   :color: light
   :icon: info
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../../Tools/machines/sunrise-eli/install_dependencies.sh
      :language: bash


.. _building-sunrise-compilation:

Compilation
-----------

Compile the dependencies and WarpX on a compute node with the following Slurm batch script.
Replace ``<your_account>`` with your Slurm account and adjust resources if needed.

.. code-block:: bash

   MACHINE_DIR="$HOME/src/warpx/Tools/machines/sunrise-eli"
   sbatch --account=<your_account> "$MACHINE_DIR/build_warpx.sbatch" "$MACHINE_DIR"

.. dropdown:: Build Script
   :color: light
   :icon: info
   :animate: fade-in-slide-down

   .. literalinclude:: ../../../../Tools/machines/sunrise-eli/build_warpx.sbatch
      :language: bash

The executable is installed under ``$WARPX_SW_DIR/packages/warpx/26.12-gcc12-openmpi413-rz-fft/bin/``.
The tested configuration is built with fast-math disabled.
The build script verifies the local source revisions and uses local dependency checkouts, so the CMake configuration does not need to fetch them on a compute node.

.. _running-cpp-sunrise:

Running
-------

Use the following example Slurm script, which requests two MPI ranks with one OpenMP thread each for a small test.
For production simulations, adjust the mesh decomposition, number of nodes, MPI ranks per node, OpenMP threads, wall time and memory as appropriate.
Avoid oversubscribing the 24 physical CPU cores per node, including threads used by numerical libraries.

.. literalinclude:: ../../../../Tools/machines/sunrise-eli/sunrise.sbatch
   :language: bash

For example, run a short smoke test using an upstream RZ laser acceleration input file.
Work in a new directory so that the test does not overwrite previous simulation output.

.. code-block:: bash

   (
       source "$HOME/sunrise_warpx.profile"
       MACHINE_DIR="$HOME/src/warpx/Tools/machines/sunrise-eli"
       EXE="$WARPX_SW_DIR/packages/warpx/26.12-gcc12-openmpi413-rz-fft/bin/warpx.rz.MPI.OMP.DP.PDP.OPMD.FFT.QED"
       INPUTS="$WARPX_SW_DIR/src/warpx-26.12/Examples/Physics_applications/laser_acceleration/inputs_test_rz_laser_acceleration_boosted_opmd"
       mkdir -p "$WARPX_SW_DIR/runs"
       RUN_DIR=$(mktemp -d "$WARPX_SW_DIR/runs/smoke.XXXXXX")
       cd "$RUN_DIR"
       printf 'Smoke test directory: %s\n' "$RUN_DIR"
       sbatch --account=<your_account> "$MACHINE_DIR/sunrise.sbatch" "$EXE" "$INPUTS" max_step=5
   )

Check that the job completes successfully and review its output and diagnostics.
For other simulations, see the :ref:`example input files <usage-examples>`.


Performance Considerations
--------------------------

The Cascade Lake CPUs on SUNRISE can incur a substantial performance penalty when processing subnormal floating-point numbers.
This was observed in an RZ PSATD laser-emission benchmark (see `issue #7626 <https://github.com/BLAST-WarpX/warpx/issues/7626>`__).
The build and run scripts above do not enable fast-math or change the floating-point environment.
See :ref:`usage-fast-math` for details on flush-to-zero (FTZ) and denormals-are-zero (DAZ).
Changing the handling of subnormal values is not yet systematically validated across WarpX use cases; verify numerical correctness and convergence against a reference run before using such optimizations.
