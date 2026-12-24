.. _usage-fast-math:

Fast Math and Lower Precision
=============================

Floating-point optimizations and reduced precision can improve performance at the cost of changing numerical results.
Their benefits and impact on accuracy depend on the simulation, hardware architecture and software stack.

.. warning::

   Fast-math optimizations, including disabling gradual underflow, are not yet systematically validated across WarpX use cases and architectures and are not officially supported.
   Use them at your own risk.
   Before using these options for production simulations, carefully validate numerical correctness and convergence against a reference simulation without these optimizations.


Fast Math
---------

The CMake option ``WarpX_FASTMATH`` (OFF by default) enables fast-math optimizations when building WarpX.
Depending on the compiler and compute backend, these optimizations may improve floating-point throughput by relaxing the usual floating-point arithmetic semantics, for example by allowing reassociation of operations or faster approximations of mathematical functions.
See the :ref:`CMake options <install-build-options>`.


Subnormal Floating-Point Arithmetic
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Arithmetic involving subnormal (denormal) floating-point numbers can significantly degrade performance on some CPU microarchitectures.
On x86, flush-to-zero (FTZ) and denormals-are-zero (DAZ) are modes of the MXCSR register that affect SSE and AVX floating-point arithmetic.
FTZ flushes underflowing results to zero, while DAZ treats subnormal input operands as zero.

A vacuum laser-emission benchmark using the RZ PSATD solver showed substantial slowdowns associated with subnormal arithmetic on Intel Cascade Lake and Ice Lake-SP CPUs.
Enabling FTZ and DAZ at runtime removed the slowdown in these benchmarks without enabling other fast-math optimizations.
In an extended Cascade Lake run, native performance recovered after the initial transient.
The benefit depends on the hardware and simulation; the speedup during a transient should not be extrapolated to a complete run.
See `WarpX issue #7626 <https://github.com/BLAST-WarpX/warpx/issues/7626>`__ for the reproducer, timings and case-specific numerical comparisons.

For standalone WarpX executables built with GCC on x86, FTZ and DAZ can be enabled independently of broader fast-math optimizations by adding the following option to the CMake configuration, if supported by the compiler:

.. code-block:: bash

   -DCMAKE_EXE_LINKER_FLAGS="-mdaz-ftz"

If other executable linker flags are already configured, append ``-mdaz-ftz`` instead of replacing them.
See the `GCC x86 options <https://gcc.gnu.org/onlinedocs/gcc-16.1.0/gcc/x86-Options.html>`__ for details.
This approach targets the standalone executable, not the Python interface, and the actual floating-point environment should be checked for all relevant MPI ranks and threads.

These modes change IEEE 754 gradual-underflow behavior and can affect numerical results.
The benchmark above does not establish their suitability for other simulation setups.


Reduced Precision
-----------------

The CMake options ``WarpX_PRECISION`` and ``WarpX_PARTICLE_PRECISION`` select the floating-point precision of fields and particles, respectively (see the :ref:`CMake options <install-build-options>`).
Lower precision can reduce memory traffic and improve performance on some hardware, but its impact on the accuracy and convergence of the quantities of interest should be assessed for each use case.
