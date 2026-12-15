# Using Bridge++ gauge fields in Julia

Gaugefields.jl can store gauge links in the standard Bridge++ `Field_G` layout
entirely in Julia. To keep a second copy in a Bridge++ CPU, QXS or GPU field,
build one optional shared library. Package installation and the default tests
do not compile or load Bridge++.

| What you want to do | What to use | Shared library |
| --- | --- | --- |
| Convert a Julia configuration or share an existing standard array | [Standard storage](#standard-storage) | None |
| Initialize Bridge++, transfer SU(3) links and reuse native storage | [Gaugefields.jl](#build-the-wrapper) | `libbridge_c.so` |
| Use the same gauge links for Wilson or Clover operators and solves | LatticeDiracOperators.jl with Gaugefields.jl | `libbridge_ldo.so` |

The combined library includes the gauge runtime. Use it alone for a session
that needs fermions. Both wrappers take an explicit library path.

The gauge wrapper exposes storage and transfers. Calling `measure_plaquette`
or `measure_polyakov_loop` on a standard Julia field converts it to a Julia
computation backend. The wrapper does not call Bridge++ measurement, gauge
action, force, smearing, flow or gauge-fixing routines.

## Upgrading from Gaugefields.jl 1.1.17

Standard Julia buffers and their index order are unchanged. If you use native
fields, rebuild the shared library with the sources bundled with 1.1.18.
An existing compatible Bridge++ archive can be reused.

| Previous interface | Gaugefields.jl 1.1.18 |
| --- | --- |
| Wrapper ABI 1 | `bridge_abi_version()` must return 2 |
| Julia type `BridgeNativeField` | `BridgeNativeGaugefield` |
| C handle `BridgeField *` | `BridgeGauge *` |
| `bridge_field_create` with a field kind | `bridge_gauge_create` without a kind argument |
| `bridge_field_write`, `bridge_field_read`, `bridge_field_destroy` | `bridge_gauge_write`, `bridge_gauge_read`, `bridge_gauge_destroy` |
| Spinors and solvers in the standalone wrapper | Combined wrapper from LatticeDiracOperators.jl 1.1.10 |

The Julia gauge calls `to_bridge_native`, `copy_bridge!`, `to_bridge` and
`close` keep their calling conventions. See the [C header](include/bridge_c.h)
for signatures and buffer sizes.

## Standard storage

Run this example in a Julia environment containing Gaugefields and JACC.
It copies a hot configuration into Bridge++ order and back.

```julia
import JACC
JACC.@init_backend
using Gaugefields

dims = (4, 4, 4, 8)
U = gauge_configuration(dims; start=:hot, seed=17)
B = to_bridge(U)
raw = bridge_buffer(B)
@assert size(raw) == (3, 3, dims..., 4)
@assert B[1][1, 2, 1, 1, 1, 1] == raw[2, 1, 1, 1, 1, 1, 1]

V = from_bridge(B, U)   # Allocate a new configuration using U as the prototype.
@assert bridge_buffer(to_bridge(V)) == raw
```

The four directions share one halo-free `ComplexF64` host array. Coordinates
are one-based and local to each rank. The logical matrix element
`B[μ][i,j,x,y,z,t]` resides at `raw[j,i,x,y,z,t,μ]`. The column varies
fastest. Pass this array directly to the C gauge functions. An extra
transpose would interchange the colors. SU(3) uses 72 doubles per local site.

| Operation | Storage and ownership |
| --- | --- |
| `gauge_configuration(dims; backend=BridgeBackend())` | Allocate four-dimensional standard storage directly. The default start is cold. |
| `to_bridge(U)` | Copy the local interior into a new standard buffer. |
| `bridge_buffer(B)` | Return the underlying array. Writes also change `B`. |
| `bridge_gaugefields(raw)` | Wrap an existing standard array without copying. Supply `PEs` and `comm` for distributed storage. |
| `from_bridge(B, U)` | Allocate independent fields matching the backend, precision and halo of `U`. |
| `copy_configuration!(B, U)` or `copy_configuration!(V, B)` | Reuse the destination and refresh its halo when present. |

Conversions support LatticeMatrices/JACC and legacy four-dimensional fields.
Single-precision destinations round the values. Real destinations require
zero imaginary parts. If `raw` borrows foreign memory, pass its owner as
`bridge_gaugefields(raw; owner)` and keep the allocation alive and unchanged
in size for the lifetime of the views.

## Build the wrapper

Build once before launching MPI ranks. Use Linux, Bash, GNU Make and an MPI
C++ compiler with the appropriate backend toolchain. Use writable output
directories without spaces, outside the source and archive directories.
The [build reference](README.md) covers Make, C clients and verification.

### Reuse a compiled Bridge++ archive

Set `bridge` to the directory containing `make.inc`, `libbridge.a` and
`include/bridge/`. Use a position-independent archive built with `-fPIC`,
MPI, OpenMP, SU(3) and standard C++ complex numbers. Keep the same compiler
and MPI environment active. This step compiles only the wrapper.

```julia
using Gaugefields

bridge = "/absolute/path/to/BridgePP/build"
root = joinpath(homedir(), "bridge-libs")
lib = Gaugefields.build_bridge_wrapper(bridge; backend=:cpu, build_root=root)
println(lib)            # Absolute path, including the filename
println(basename(lib))  # libbridge_c.so
@assert isfile(lib)
```

For a fermion calculation, use `LatticeDiracOperators.build_bridge_wrapper`
in place of `Gaugefields.build_bridge_wrapper` after loading both packages.
It returns the path to `libbridge_ldo.so`.

### Build Bridge++ from source

If you have a source tree, use this complete CPU example. The first call
configures and compiles an unmodified copy of Bridge++ in a fresh directory.
The second links the wrapper. The build helpers apply no patches.

```julia
using Gaugefields

root = joinpath(homedir(), "bridge-libs")
bridge = Gaugefields.build_bridge(
    "/absolute/path/to/BridgePP";
    backend=:cpu,
    build_root=root,
    cxx="mpic++",
    cxxflags="-O3 -march=native -fopenmp -fPIC",
    jobs=16,
)
lib = Gaugefields.build_bridge_wrapper(bridge; backend=:cpu, build_root=root)
@show bridge lib
```

For this example, the paths under `root` are

```text
cpu/
├── upstream/build/      (bridge)
│   ├── include/bridge/
│   ├── libbridge.a
│   └── make.inc
└── libbridge_c.so       (lib)
```

Reuse `bridge` for later wrapper builds. Choose a fresh build root for a
new archive or compiler configuration. Each helper creates a separate
temporary directory if `build_root` is omitted. These directories survive
Julia exit but can be removed by system cleanup.

### Compiler and backend selection

Pass the same `backend` to both helpers. The default is `:cpu`.
The following settings apply when `cxx` and `cxxflags` are omitted.

| Backend | MPI C++ driver | Default compiler options |
| --- | --- | --- |
| `:cpu` | `mpic++` | `-O3 -std=gnu++11 -fopenmp -fPIC` |
| `:qxs` | `mpic++` | `-O3 -std=gnu++14 -fopenmp -fPIC` |
| `:gpu` | `mpic++` with `OMPI_CXX=nvc++` | `-O3 -std=c++14 -mp -acc -gpu=cc90 -fPIC` |
| `Symbol("qxs-acle")` | `mpiFCCpx` | `-Nclang -O3 -std=c++14 -fopenmp -fPIC` |

- `cxx` accepts an MPI C++ driver name or path. With Open MPI, check the
  underlying compiler with `mpic++ --showme:command`.
- `cxxflags` replaces the defaults. Supply a space-separated string without
  shell quoting or Make expressions. Include threading and accelerator
  options. The build adds `-fPIC` if absent. Use `-march=native` only when
  the execution nodes support the build host's instruction set.
- `gpu_arch` sets the target in the default GPU flags. The default `"cc90"`
  targets H100. With custom flags include the target in `cxxflags`.
- `jobs` controls parallel compilation of Bridge++ and defaults to 12.
  The wrapper reads the selected compiler and options from `make.inc`.

## Use a native field

Run the following in a fresh Julia session after building the CPU wrapper.
The example uses the saved path and runs no compiler. Change the backend
directory and filename to match the library you built.

```julia
using Gaugefields

lib = joinpath(homedir(), "bridge-libs", "cpu", "libbridge_c.so")
@assert isfile(lib)
B = gauge_configuration((4, 4, 4, 8); backend=BridgeBackend())
ctx = BridgeContext(lib, B)
native = to_bridge_native(B, ctx)
restored = to_bridge(native)
@assert bridge_buffer(restored) == bridge_buffer(B)

# Change one identity link to diag(-1, -1, 1) and reuse both allocations.
B[1][1, 1, 1, 1, 1, 1] = -1
B[1][2, 2, 1, 1, 1, 1] = -1
copy_bridge!(native, B)
copy_bridge!(restored, native)
@assert bridge_buffer(restored) == bridge_buffer(B)
close(native)
close(ctx)
```

`BridgeContext(lib, U)` reads the lattice geometry from the configuration.
It checks the ABI on every rank. Relative paths are resolved from `pwd()`.
Inspect `ctx.library_path` to see which file was loaded.

`to_bridge_native(U, ctx)` accepts an ordinary Julia configuration or a
standard field. It allocates an independent C++ field and copies the links.
The CPU backend uses standard order, QXS packs SIMD tiles, and OpenACC
transfers the packed field to GPU memory. Updates require an explicit copy.
`to_bridge(native)` returns a new standard Julia field.

`bridge_handle(native)` borrows an opaque C handle. It is valid while
`native` is open and cannot be used as a pointer to the raw link array.
Close native handles before the context. The do-block form of
`to_bridge_native` closes the field when the block exits. Use one
initialization and shutdown cycle per process.

## MPI and GPU runs

Use the same MPI implementation for the compiler, launcher and MPI.jl.
Load MPI.jl before constructing distributed fields. Every rank must use
the same global geometry and backend, open a compatible library, and call
the wrapper collectively in the same order on `MPI.COMM_WORLD`.

Save the example below as `roundtrip.jl`. Two ranks split the time axis
of a global `4 × 4 × 4 × 8` lattice into two local `4 × 4 × 4 × 4` blocks.

```julia
using Gaugefields, MPI

MPI.Initialized() || MPI.Init()
n = MPI.Comm_size(MPI.COMM_WORLD)
B = gauge_configuration((4, 4, 4, 8); backend=BridgeBackend(),
                        process_grid=(1, 1, 1, n))
ctx = BridgeContext(only(ARGS), B)
to_bridge_native(B, ctx) do native
    @assert bridge_buffer(to_bridge(native)) == bridge_buffer(B)
end
close(ctx)
@assert !MPI.Finalized()
```

```sh
export OMP_NUM_THREADS=1
mpirun -n 2 julia --project=. roundtrip.jl "$HOME/bridge-libs/cpu/libbridge_c.so"
```

- Each process-grid dimension must divide the corresponding global extent.
  Conversion redistributes blocks when Julia and Bridge++ rank orders differ.
- QXS requires local x divisible by 4 and local y divisible by 2.
- On NVIDIA systems, make the HPC SDK runtime libraries visible to Julia.
  OpenACC assigns GPUs by node-local rank modulo the number of visible
  devices. Use one host thread per GPU rank.
- When MPI.jl starts MPI, it retains finalization responsibility. When
  the wrapper starts MPI, closing the owning context also finalizes MPI.

## Verification and troubleshooting

The [conversion example](../../examples/bridgepp/conversion.jl) runs with
Julia alone or with an explicit wrapper path. The [C and MPI checks](README.md#verification)
exercise native transfers. Bridge++ 2.1.3 was tested on CPU, QXS General
and NVIDIA OpenACC with one and two ranks. The Fujitsu ACLE target still
needs validation on the target hardware.

| Symptom | Check |
| --- | --- |
| Missing or incompatible `bridge_abi_version` | Rebuild the wrapper from the installed package and restart Julia. |
| Linker requests `-fPIC` | Rebuild the upstream archive with position-independent code. |
| Missing fermion entry points | Use the combined `libbridge_ldo.so` for the entire process. |
| Context cannot close | Close all native fields and solvers first. |
