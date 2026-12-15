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
