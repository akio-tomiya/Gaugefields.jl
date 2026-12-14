---
name: bridgepp-c
description: Build, link, test, or troubleshoot the optional Gaugefields.jl C wrapper for Bridge++ 2.1.3 on CPU, QXS, or NVIDIA OpenACC. Use for libbridge_c.so, MPI compatibility, and explicit BridgeContext library selection.
---

# Link Bridge++ to Gaugefields.jl

Work from the directory containing this file and the [Makefile](Makefile).
If starting from an installed package, locate it with
`joinpath(pkgdir(Gaugefields), "optional", "bridgepp-c")` after loading
Gaugefields. The directory is portable. Use a writable external build root
for a read-only package installation.

## Select inputs

- Locate the user's configured Bridge++ source tree. Check that `VERSION`
  reads `2.1.3` and that `Makefile`, `Makefile_target.inc` and `src/Makefile`
  exist. If sources are missing, point to the [Bridge++ project](https://bridge.kek.jp/Lattice-code/).
  An installed archive alone cannot supply the required changes.
- Choose the requested backend. For a CPU smoke test use `cpu` with GNU C++.
  Use `qxs` for portable QXS General, `qxs-acle` for Fujitsu SVE, or `gpu`
  for NVIDIA OpenACC. See [build options](README.md#build-and-run) for
  compiler requirements, GPU architecture and local SIMD tile sizes.
- Use one MPI installation for the compiler wrappers, launcher and MPI.jl.
  Check `mpic++ -show` or `mpic++ --showme` and the active Julia project's
  `using MPI; MPI.versioninfo()`. For Open MPI with NVIDIA use
  `OMPI_CXX=nvc++ mpic++ --showme`. Keep the same toolchain environment
  when running Julia. Use a fresh output root when changing the source,
  compiler, MPI runtime or GPU architecture.

## Build and verify

Set `BRIDGE_SOURCE` to the absolute source path, `BUILD_ROOT` to a writable
absolute path without spaces, and `BACKEND` to the selected target. Export
all three in the build shell. Use an absolute `JULIA_PROJECT` pointing to
the environment that contains Gaugefields.

```sh
make
lib="$BUILD_ROOT/$BACKEND/libbridge_c.so"
nm -D --defined-only "$lib" | grep -E 'bridge_(init|field_create|solver_create_native_ex|solve_native)'
ldd "$lib"
make check
OMP_NUM_THREADS=1 julia --project="$JULIA_PROJECT" tests/test_gaugefields.jl "$lib"
```

The [build script](build-bridge.sh) applies the [compatibility patch](bridge-2.1.3.patch)
to a staged copy and builds `libbridge.a` with `-fPIC`. The wrapper includes
the generated `bridge.mk` to reuse that build's MPI compiler, macros, headers
and `-L… -lbridge` flags. The version script exports the C ABI. The static
archive is embedded in `libbridge_c.so`. Expect dynamic MPI dependencies in
`ldd`. Resolve any missing runtime libraries before testing. For undefined
symbols or relocation errors, inspect `$BUILD_ROOT/$BACKEND/bridge.mk` and
rebuild with matching flags. Keep the original Bridge++ tree unchanged.

Run tests on a compatible execution host. For MPI run `make check-mpi`
with two ranks. Set `MPIRUN` for the site's launcher if needed. If
LatticeDiracOperators with Bridge++ support, JACC and MPI.jl are available,
run the [independent Julia Wilson check](tests/test_julia_wilson.jl) in
a fresh process, passing the same library argument as above. Repeat under
the launcher for distributed workloads. See [verification](README.md#verification).

Return the absolute library path, backend, checks run and any untested
targets. Show the caller how to pass that exact path to
`BridgeContext(lib, U)`. Use the same backend and collective call order
on every rank. Close the solver and fields before the context.
