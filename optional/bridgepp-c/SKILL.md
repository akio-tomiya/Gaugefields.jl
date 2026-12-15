---
name: bridgepp-c
description: Build, link, test, or troubleshoot the optional Gaugefields.jl C wrapper for Bridge++ on CPU, QXS, or NVIDIA OpenACC. Use for libbridge_c.so, MPI compatibility, and explicit BridgeContext library selection.
---

# Link Bridge++ to Gaugefields.jl

Use the [Julia guide](bridge.md) to choose the gauge or combined library.
Work from the directory containing this file and the [Makefile](Makefile).
If starting from an installed package, locate it with
`joinpath(pkgdir(Gaugefields), "optional", "bridgepp-c")` after loading
Gaugefields. The directory is portable. Use a writable external build root
for a read-only package installation.

## Select inputs

- Prefer an existing Bridge++ build with `libbridge.a` compiled with
  `-fPIC`, `make.inc` and `include/bridge/`. Otherwise locate the source
  tree with `src/`, `VERSION`, `Makefile_target.inc` and either `Makefile`
  or `Makefile.in` plus `makeconfig.sh`. Never patch the original or staged
  sources. The tested release is 2.1.3.
- Choose the requested backend. For a CPU smoke test use `cpu` with GNU C++.
  Use `qxs` for portable QXS General, `qxs-acle` for Fujitsu SVE, or `gpu`
  for NVIDIA OpenACC. See [build options](README.md#other-targets) for
  compiler requirements, GPU architecture and local SIMD tile sizes.
- Use one MPI installation for the compiler wrappers, launcher and MPI.jl.
  Check `mpic++ -show` or `mpic++ --showme` and the active Julia project's
  `using MPI; MPI.versioninfo()`. For Open MPI with NVIDIA use
  `OMPI_CXX=nvc++ mpic++ --showme`. Keep the same toolchain environment
  when running Julia. Use a fresh output root when changing the source,
  compiler, MPI runtime or GPU architecture.

For a source build, pass `cxx` and `cxxflags` to
`Gaugefields.build_bridge` or export `BRIDGE_CXX` and `BRIDGE_CXXFLAGS`.
Custom flags replace the defaults. Include any required threading and
accelerator flags. Verify `CXX` and `CXXFLAGS` in the generated `make.inc`.
The wrappers reuse that configuration.

## Build and verify

Set `BRIDGE_BUILD` to the absolute build path or `BRIDGE_SOURCE` to the source path, `BUILD_ROOT` to a writable
absolute path without spaces, and `BACKEND` to the selected target. Export
all three in the build shell. Use an absolute `JULIA_PROJECT` pointing to
the environment that contains Gaugefields.

```sh
make
lib="$BUILD_ROOT/$BACKEND/libbridge_c.so"
nm -D --defined-only "$lib" | grep -E 'bridge_(abi_version|init|gauge_create|gauge_write|gauge_read)'
ldd "$lib"
make check
OMP_NUM_THREADS=1 julia --project="$JULIA_PROJECT" tests/test_gaugefields.jl "$lib"
```

For prebuilt input use `make wrapper` or `Gaugefields.build_bridge_wrapper`.
For source input unset `BRIDGE_BUILD` and run `make bridge` or
`Gaugefields.build_bridge` first. The [build script](build-bridge.sh)
compiles an unmodified copy with `-fPIC`. Inspect `make.inc` in the selected
build directory and `ldd` output for toolchain or runtime mismatches.
The version script exports the C ABI. The archive is linked into the wrapper.

Run tests on a compatible execution host. For MPI run `make check-mpi`
with two ranks. Set `MPIRUN` for the site's launcher if needed. If the
Julia check reports a missing or incompatible `bridge_abi_version`, rebuild
from the wrapper sources bundled with the active Gaugefields installation
in a fresh output directory. See [verification](README.md#verification).

Return the absolute library path, backend, checks run and any untested
targets. Show the caller how to pass that exact path to
`BridgeContext(lib, U)`. Use the same backend and collective call order
on every rank. Close all handles before the context.
