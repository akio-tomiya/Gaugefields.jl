# Running Gaugefields tests

Run the default suite from the repository root.

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

The default suite and CI skip LCNN gradient and training runs and the
gauge-fixing suites. LCNN reference outputs, LuxCore, loss functions,
optimizer updates and HDF5 conversion remain covered. The Enzyme
molecular dynamics tests also run by default.

Enable either group for development by setting its environment variable
before starting Julia. Set both to run both groups with the default suite.

```sh
GAUGEFIELDS_TEST_LCNN_GRADIENTS=true julia --project=. -e 'using Pkg; Pkg.test()'
GAUGEFIELDS_TEST_GAUGE_FIXING=true julia --project=. -e 'using Pkg; Pkg.test()'
```

The LCNN switch enables the Enzyme parameter and link gradients, loss
derivatives, gradient accumulation and training with `fit!`. The gauge
fixing switch enables the LatticeMatrices, fused and backend agreement
tests in `runtests.jl`.

Run the [MPI gauge-fixing tests](gaugefixing_fused.md) separately to
check one- and two-rank configurations.

## Optional link layout tests

The regular suite includes a small construction and layout propagation check.
Run these longer comparisons in an environment with Gaugefields, JACC and
LatticeMatrices 1.3 or later. Use the same commands in separate JACC threads
and CUDA environments. Run the MPI command with MPI.jl available and two
ranks. CUDA with MPI requires one visible device per local rank.

```sh
julia --project=. test/link_layouts.jl
julia --project=. test/layout_io.jl
julia --project=. test/layout_dynamics.jl
mpiexec -np 2 julia --project=. test/MPIJACCtest/link_layouts.jl
```

The comparisons cover all eight built-in combinations in two to four
dimensions, copies and shifts, Bridge++ conversion, portable I/O,
stout smearing, forces and two molecular dynamics steps. The MPI test
also checks a nonperiodic boundary phase across rank boundaries.

## Optional Wilson path sums

Use the same threads and CUDA environments as above. The following tests
compare four-dimensional path sums with repeated single-path evaluations.
They cover plaquettes, staples, mixed lengths, aliased output, shifted
reads, forces and scratch release on standard and even-odd layouts.

```sh
julia --project=. test/wilson_path_sums.jl
mpiexec -np 2 julia --project=. -e 'using MPI; MPI.Init(); include("test/wilson_path_sums.jl")'
```
