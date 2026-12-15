# Building the Bridge++ gauge wrapper

Start with the [Julia guide](bridge.md) for the supported operations,
[migration from 1.1.17](bridge.md#upgrading-from-gaugefieldsjl-1117),
[Julia build helpers](bridge.md#build-the-wrapper) and
[MPI examples](bridge.md#mpi-and-gpu-runs). This reference covers GNU Make,
the [C API](include/bridge_c.h) and the optional tests.

The standalone library `libbridge_c.so` provides the runtime and SU(3)
gauge transfers with C ABI 2. For fermions, build the combined
`libbridge_ldo.so` from LatticeDiracOperators.jl and use that single file
throughout the process.

Run the commands below in this directory. To locate it in an installed
Julia package, use

```julia
using Gaugefields
println(joinpath(pkgdir(Gaugefields), "optional", "bridgepp-c"))
```

## Link an existing archive with Make

Use an archive compiled with `-fPIC` for MPI, OpenMP, SU(3) and standard
C++ complex numbers. The build directory must contain `libbridge.a`,
`make.inc` and `include/bridge/`. Keep the original compiler and MPI
environment active. The wrapper reads the flags from `make.inc` and
links the archive without rebuilding it.

```sh
export BRIDGE_BUILD=/absolute/path/to/BridgePP/build
export BUILD_ROOT="$HOME/bridgepp-build/gauge"
export BACKEND=cpu OMP_NUM_THREADS=1
make wrapper
lib="$BUILD_ROOT/$BACKEND/libbridge_c.so"
make check
make check-mpi
```

A linker diagnostic about relocations or `-fPIC` means that a compatible
archive is needed. Build a fresh archive in another directory. When moving
to a new Bridge++ release, verify its generated `make.inc`, headers and C++
API with the optional tests. These instructions were tested with 2.1.3.
No patches or exact version checks are applied. Use an output root outside
the source and archive directories. For manual loading keep the library
resident until process exit. Bridge++ 2.1.3 installs a process-wide C++
termination handler. `BridgeContext` uses `RTLD_NODELETE` for this reason.

## Build from source with Make

Use Linux, Bash, GNU Make, a C11 compiler, MPI with C++ support and a
[Bridge++](https://bridge.kek.jp/Lattice-code/) source tree. Supply
`VERSION`, `Makefile_target.inc`, `src/` and either `Makefile` or
`Makefile.in` with `makeconfig.sh`. The build runs configuration if needed
and compiles the unmodified sources under `$BUILD_ROOT/$BACKEND/upstream`.
See the [license](BridgePP-LICENSE.txt).

Use a writable build root without spaces and choose a new one when changing
source trees, compilers, MPI installations or GPU architectures.

```sh
unset BRIDGE_BUILD
export BRIDGE_SOURCE=/absolute/path/to/BridgePP
export BUILD_ROOT="$HOME/bridgepp-build/gauge"
export BACKEND=cpu JOBS=8 OMP_NUM_THREADS=1
mpic++ --showme
make bridge   # Create $BUILD_ROOT/$BACKEND/upstream/build/libbridge.a.
make          # Link the wrapper and build the C examples.
lib="$BUILD_ROOT/$BACKEND/libbridge_c.so"
make check
make check-mpi
```

The default build root is `./build`. The default compiler job count is 12.
To customize the source build, export `BRIDGE_CXX` and `BRIDGE_CXXFLAGS`
before `make bridge`. Keep both settings for subsequent Make commands in
that build root. See [compiler options](bridge.md#compiler-and-backend-selection).

The example prints `Gauge round trip passed` on each rank. For an MPI
implementation without `--showme`, use `mpic++ -show`. Use `MPIRUN` to
override the launcher, for example `make check-mpi MPIRUN=mpiexec`.

## Other targets

Keep the same source and build root. Select one target before running the
checks. Each backend has a separate output directory.

```sh
# Portable QXS General with GNU C++
export BACKEND=qxs
make
make check
make check-mpi

# NVIDIA OpenACC with the NVIDIA HPC SDK and Open MPI
export BACKEND=gpu GPU_ARCH=cc90 CUDA_VISIBLE_DEVICES=0,1
command -v nvc++
OMPI_CXX=nvc++ mpic++ --showme
make
make check
make check-mpi
```

For H100 use `GPU_ARCH=cc90`. Put the HPC SDK compilers on PATH and make
their runtime libraries visible to the loader. The wrapper assigns devices
round-robin by node-local MPI rank. Set one host thread per GPU rank.
For Fujitsu SVE use `make BACKEND=qxs-acle` with `mpiFCCpx` and `mpifccpx`,
then run the checks on the target system. Both QXS targets require local
x divisible by 4 and local y divisible by 2.

## Verification

Set `JULIA_PROJECT` to an absolute environment directory containing
Gaugefields.jl. Use the same MPI installation for the launcher, the wrapper
and MPI.jl. In an environment with MPI.jl and MPIPreferences installed, use
`julia -e 'using MPIPreferences; MPIPreferences.use_system_binary()'`
to select the system MPI and restart Julia. Check with
`julia -e 'using MPI; MPI.versioninfo()'`.

```sh
export JULIA_PROJECT=/absolute/path/to/julia-environment
lib="$BUILD_ROOT/$BACKEND/libbridge_c.so"
ldd "$lib"
nm -D --defined-only "$lib" | grep bridge_gauge_create
julia tests/test_gaugefields.jl "$lib"
mpirun -n 2 julia tests/test_gaugefields.jl --mpi "$lib"
```

To compile the [C example](example.c) independently, use the same headers
and library directory as the build.

```sh
out="$BUILD_ROOT/$BACKEND"
cc -std=c11 -Iinclude example.c -L"$out" -lbridge_c \
    -Wl,-rpath,"$out" -o "$out/gauge_example"
"$out/gauge_example"
```

## Native field lifetime

Use one initialization cycle per process. If the wrapper starts MPI,
`bridge_shutdown` calls the full Bridge++ finalizer. If MPI is already
running, the wrapper closes the thread manager and leaves finalization
to the caller. Bridge++ communicator state then lasts until process exit.
Use matching call order on every rank. Release all fields before shutdown.

See [native fields in Julia](bridge.md#use-a-native-field) for a complete
round trip and [SKILL.md](SKILL.md) for build diagnostics.
