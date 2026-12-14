# Bridge++ Wilson solver for C

The shared library exposes a double-precision SU(3) Wilson operator and
selectable solvers through [a C header](include/bridge_c.h). The standard CPU, QXS and NVIDIA
OpenACC builds have the same ABI. Select one library per process.

## Build and run

This optional bundle builds independently of Julia package installation.
It contains the wrapper sources and a [linking skill](SKILL.md). You can
copy this directory as a unit or direct an agent to its SKILL.md.
Supply a configured [Bridge++](https://bridge.kek.jp/Lattice-code/) 2.1.3
source tree with its Makefile. The [upstream license](BridgePP-LICENSE.txt)
is included alongside the patch for that version.

Use GNU Make, Bash, GNU patch, a C11 compiler and MPI with C++ support
on Linux. Run the commands from this directory. Set `BRIDGE_SOURCE` to
the absolute path of the original source tree. The build copies it into
the output directory, patches the copy, enables MPI, OpenMP, SU(3) and
optimized Wilson code, and links the resulting position-independent
`libbridge.a` into `libbridge_c.so` using the generated compiler settings.
An unpatched Bridge++ archive lacks the wrapper's MPI lifetime and
nonconvergence changes.

```sh
export BRIDGE_SOURCE=/path/to/BridgePP-2.1.3
make
OMP_NUM_THREADS=1 ./build/cpu/example
make check
make check-mpi
```

The default output is `build/cpu/libbridge_c.so`. Use `JOBS` to control the
number of compiler processes (default 12). Choose a fresh `BUILD_ROOT`
when changing source, compiler, MPI or GPU architecture. The generated
Makefile settings contain absolute paths. For a read-only installation,
use a writable output path without whitespace. For example, in a shell
where `BRIDGE_SOURCE` is set, run

```sh
export BUILD_ROOT="$HOME/bridgepp-build"
make BACKEND=cpu check
lib="$BUILD_ROOT/cpu/libbridge_c.so"
OMP_NUM_THREADS=1 julia --project="$JULIA_PROJECT" tests/test_gaugefields.jl "$lib"
```

Set `JULIA_PROJECT` to the absolute directory of the Julia environment
containing Gaugefields. This round trip needs no solver package.
The examples below assume the default output directory. Substitute the
chosen output root for `build` in file paths if using `BUILD_ROOT`.

For the portable QXS General implementation use the GNU C++ toolchain.

```sh
make BACKEND=qxs
make BACKEND=qxs check
make BACKEND=qxs check-mpi
OMP_NUM_THREADS=2 mpirun -n 4 build/qxs/test_mpi 2 2 1 1
```

For Fugaku, `make BACKEND=qxs-acle` selects the Fujitsu Clang target
and the ARM SVE ACLE implementation. This build requires the target
toolchain (`mpiFCCpx` and `mpifccpx`) and a compatible target MPI.
Run its binaries on the target system.

Both QXS builds use double-precision SIMD tiles of 4 sites in x and 2
in y. Each rank's local x extent must be divisible by 4 and its local y
extent by 2. `bridge_init` returns `BRIDGE_INVALID_ARGUMENT` for a partial
tile. For example, an 8×4×4×8 lattice with a 2×2×1×1 grid has valid
local extents of 4×2×4×8.

For the NVIDIA build put the HPC SDK compiler directory on PATH. The
default target is H100 (`GPU_ARCH=cc90`). Each node assigns visible devices
round-robin by node-local MPI rank. Use one host thread per GPU rank.

```sh
export CUDA_VISIBLE_DEVICES=0,1
make BACKEND=gpu
OMP_NUM_THREADS=1 ./build/gpu/example
make BACKEND=gpu check
make BACKEND=gpu check-mpi
```

To link [the point-source example](example.c) separately with a C compiler,
run the following from the project root. Replace `cpu` with the selected backend name.

```sh
cc -std=c11 -Iinclude example.c -Lbuild/cpu -lbridge_c \
    -Wl,-rpath,"$PWD/build/cpu" -o build/point
OMP_NUM_THREADS=1 ./build/point
```

## Data and lifetime

- Initialize once with global dimensions and a process grid in x,y,z,t order.
  Use `bridge_local_geometry` to get the rank's local extents and zero-based
  global origin. Pass only the local interior, with x varying fastest.
- The original solver API takes four host pointers for links. Each points to packed, column-major
  complex 3 by 3 matrices, one per site. Spinors are packed complex
  3 by 4 arrays per site, with color varying fastest. Each complex number
  is a pair of doubles in real, imaginary order. See the header for offsets.
- Each solver owns its gauge copy and scratch fields. Input buffers may be
  reused after the call. Call `bridge_solver_set_gauge` when the links change.
  On the GPU the converted links remain on the device between solves.
- The Wilson operator uses the Chiral representation, r = 1, and
  D = 1 - kappa H with the unscaled (1 ± gamma) hopping projectors.
  Specify each fermion boundary sign as +1 or -1.
- The target tolerance is an unsquared relative residual in [1e-16, 1).
  The solver reports the true relative residual and Bridge++'s solver-specific count.
  CG counts normal-operator steps and flexible BiCGStab counts outer
  operations. This count can exceed the iteration limit. A zero source
  returns a zero solution. Check the status on every call.
- Call from the main thread, in matching order on all ranks of MPI_COMM_WORLD.
  The wrapper checks that global dimensions, process grid and solver settings
  agree across ranks. Use identical handle order on all ranks. Calls are
  serialized by the caller. Destroy each handle once before shutdown.
  If the application initialized MPI, it retains responsibility for finalizing
  MPI. Otherwise the wrapper initializes and finalizes MPI. Call shutdown
  also after a failed initialization that started MPI.
- The build applies [a small patch](bridge-2.1.3.patch) to a private source
  copy under `build/`. It keeps MPI ownership in the wrapper, frees Bridge++
  communicators, avoids installing a process-wide terminate handler, and
  returns the last iterate on nonconvergence. It also handles an exact
  intermediate solution in complex BiCGStab and preserves meaningful counts
  on iteration exhaustion in packed CG and flexible BiCGStab.
  Fatal errors inside other Bridge++ or MPI paths can still terminate a process.

## Choosing a solver

All entry points solve the original Wilson system D x = b. The original
constructors keep complex BiCGStab as their default. For a native gauge
use `bridge_solver_create_native_ex` with a zero-initialized
`BridgeSolverOptions`. A solver created this way accepts both host and
native spinors. All ranks must pass identical settings. The wrapper checks
the settings collectively before creating the solver.

| C method | Standard CPU | QXS and OpenACC | Additional options |
| --- | --- | --- | --- |
| `BRIDGE_BICGSTAB` | yes | yes | complex inner products |
| `BRIDGE_CGNR` | yes | yes | normal equations with D†D |
| `BRIDGE_CGNE` | yes | | normal equations with DD† |
| `BRIDGE_GMRES` | yes | | set `krylov_dim` to the restart length |
| `BRIDGE_BICGSTAB_L`, `BRIDGE_BICGSTAB_DS_L`, `BRIDGE_BICGSTAB_IDS_L` | yes | | set `krylov_dim` to L |
| `BRIDGE_BICGSTAB_REAL` | | yes | real inner products |
| `BRIDGE_FBICGSTAB` | | yes | requires `BRIDGE_MIXED_PRECISION` |

For CGNR and CGNE the internal relative tolerance is one tenth of the
requested tolerance, bounded below by the Bridge++ precision threshold.
The wrapper recomputes the original Wilson residual to decide convergence.
For GMRES and BiCGStab(L), one iteration can contain several operator calls.

For example, after creating a native gauge `g`, solve with a double precision
outer solver and a single precision inner solver as follows.

```c
BridgeSolverOptions opts = {0};
opts.method = BRIDGE_FBICGSTAB;
opts.preconditioner = BRIDGE_MIXED_PRECISION;
opts.inner_method = BRIDGE_BICGSTAB;  /* BRIDGE_CGNR also works */
opts.inner_max_iterations = 100;
opts.inner_tolerance = 1e-4;
BridgeSolver *s = NULL;
int rc = bridge_solver_create_native_ex(&s, g, kappa, bc, 1000, 1e-12, &opts);
```

Check `rc` before use. Query `bridge_solver_supported(method, preconditioner,
inner_method)` after initialization. Use zero for both unused arguments.
QXS single precision requires local x and y sizes divisible by four.
The single precision gauge is recreated on each gauge update. Inner
tolerance is relative and must be in [1e-7, 1). Leave unused options zero.

## Standard and native layouts

Use `bridge_solver_create_field_g` and `bridge_solver_set_gauge_field_g` for
a contiguous standard Field_G array. Pass the byte count of the entire
local buffer. It contains 72 doubles per site across the four directions.
These calls copy directly without swapping the two color indices. The
four-pointer API still transposes column-major color matrices.

For repeated operations, `bridge_field_create` converts a standard Field_G
or Field_F host array into an owned `BridgeField`. The CPU build keeps the
standard layout. The OpenACC build uses the Bridge++ lexicographic index
and gauge or spinor conversion routines, including site padding and device
transfer. A host staging array is retained. Use `bridge_field_write` to
refresh a field and `bridge_field_read` to copy back to standard order.
All lengths are in bytes. Select the architecture by loading the appropriate
shared library.

The QXS builds use `AField<double, QXS>` and the Bridge++ lexicographic
index for both gauge fields and spinors. Standard-to-native conversion
only changes the layout. The Wilson kernel takes Dirac components with
the QXS gamma-4 convention. The wrapper rotates spinors before and after
each operator application or solve so the API always uses Chiral components.
Boundary signs apply to the solver's copy of the gauge field.

Pass a converted gauge to `bridge_solver_create_native` or
`bridge_solver_set_gauge_native`. The operator takes an independent copy,
including a device-to-device copy for OpenACC. Use `bridge_apply_native`
and `bridge_solve_native` with distinct input and output spinor handles.
Destroy each native field with `bridge_field_destroy` before shutdown.
Every handle belongs to the library instance that created it.

### Using QXS from Julia

Pass the wrapper file explicitly when creating a context. Relative paths
start at the current working directory. This example runs from the wrapper
project directory and selects the QXS build.
Here `U` and `x` are a Julia gauge configuration and a Wilson spinor with
matching geometry. Release handles in reverse order.

```julia
using Gaugefields, LatticeDiracOperators
lib = abspath("build/qxs/libbridge_c.so")
ctx = BridgeContext(lib, U)
gauge = to_bridge_native(U, ctx)
spinor = to_bridge_native(x, ctx)
@assert bridge_buffer(to_bridge(gauge)) == bridge_buffer(to_bridge(U))
@assert bridge_buffer(to_bridge(spinor)) == bridge_buffer(to_bridge(x))
close(spinor)
close(gauge)
close(ctx)
```

## Verification

[The C test](tests/test_wilson.c) constructs a known solution on a 4×4×4×8
lattice (8×4×4×8 for QXS) and independently evaluates its Wilson stencil, including temporal
antiperiodicity. It checks the operator and inverse on unit links and then
on site-dependent complex SU(3) links with off-diagonal entries. It also
checks two solver handles, forced nonconvergence, a zero source and shutdown
ordering. The two-rank test splits time and uses MPI again after shutdown.

The native tests also check byte-exact gauge and spinor readback, invalid buffer sizes,
field kinds, handle lifetime and the independent Wilson reference. The
[Julia integration test](tests/test_julia.jl) uses a Julia environment with
Gaugefields and LatticeDiracOperators providing the Bridge++ field APIs,
JACC and MPI.jl configured for the same MPI library as the wrapper.

The [Julia Wilson solve](tests/test_julia_wilson.jl) builds the right-hand
side with the Julia Wilson operator on a hot gauge configuration. It solves
with Bridge++ BiCGStab and checks both the solution error and the original
equation using the Julia operator. Both norms include all MPI ranks.
Set `JULIA_PROJECT` to the absolute path of the environment described above.

```sh
OMP_NUM_THREADS=1 julia --project="$JULIA_PROJECT" tests/test_julia_wilson.jl build/cpu/libbridge_c.so
OMP_NUM_THREADS=1 mpirun -n 2 julia --project="$JULIA_PROJECT" tests/test_julia_wilson.jl build/gpu/libbridge_c.so
OMP_NUM_THREADS=1 julia --project="$JULIA_PROJECT" tests/test_julia_serial.jl build/cpu/libbridge_c.so
OMP_NUM_THREADS=1 julia --project="$JULIA_PROJECT" tests/test_julia.jl build/cpu/libbridge_c.so
OMP_NUM_THREADS=1 mpirun -n 4 julia --project="$JULIA_PROJECT" tests/test_julia.jl build/qxs/libbridge_c.so
OMP_NUM_THREADS=1 mpirun -n 2 julia --project="$JULIA_PROJECT" tests/test_julia.jl build/gpu/libbridge_c.so
```
