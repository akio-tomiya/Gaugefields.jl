# Changes

## v1.2.0

- Require LatticeMatrices.jl 1.3.0 or later in the 1.x series.
- Choose the physical layout of gauge links in 2D, 3D and 4D with
  `layout` on the default `LatticeMatricesBackend()`. Omitting the keyword
  preserves the original field type and memory order.
- Select a layout when creating a configuration with `gauge_configuration`
  or reading a portable JLD2, NERSC or MILC file with `load_configuration`.
  The historical `Initialize_Gaugefields` and `Initialize_4DGaugefields`
  constructors accept `layout` with `isMPILattice=true`.

### Faster Wilson path sums in 4D

The LatticeMatrices backend now adds three-link staples and four-link
plaquettes directly from the multiplication buffers. This avoids a field
copy and a halo update per path when summing independent fields. Single-path
evaluation still writes the result and updates its halo. Other path lengths
and calls with overlapping buffers retain the original copy order.

### Choosing a gauge-link layout

Pass a layout directly to the constructor. To change the storage of an
existing configuration, allocate a destination with the same geometry and
halo width, then call `copy_configuration!`. This example groups sites by
parity and stores real and imaginary parts separately in blocks of 32 sites.

```julia
import JACC
JACC.@init_backend
using Gaugefields
import LatticeMatrices as LM

dims = (4, 4, 4, 8)
U = gauge_configuration(dims; start=:hot, seed=17)
layout = LM.EvenOddLayout(LM.SplitComplexLayout{32}())
V = gauge_configuration(dims; layout)
copy_configuration!(V, U)
@assert LM.lattice_layout(V[1].U) == layout
@assert measure_plaquette(V) ≈ measure_plaquette(U)
```

| Layout | Storage order |
| --- | --- |
| `LM.StandardLayout()` | Native memory order with a distinct Julia field type |
| `LM.SiteFirstLayout()` | Consecutive sites for each matrix component |
| `LM.BlockedLayout{B}()` | Blocks of `B` sites for each matrix component |
| `LM.SplitComplexLayout{B}()` | Separate real and imaginary parts within each block of `B` sites |

Wrap any of these layouts in `LM.EvenOddLayout(...)` to store even sites
before odd sites. At least one local checkerboard dimension must be even.
A positive block width `B` must divide the local volume on every rank, or
half the local volume for even-odd storage. The example therefore requires
a local volume divisible by 64. Split-complex layouts require complex elements.

`similar` and `copy_configuration` preserve the selected layout.
`load_configuration!` uses the destination's layout. Conjugate momenta
retain native real storage. For packed links, native smearing reuses four
additional input fields in its cache and writes the result in the selected
layout.

See the [layout guide](docs/src/highlevelapi.md#latticematrices-gauge-link-storage)
and [optional layout tests](test/README.md#optional-link-layout-tests).

## v1.1.18

- **Breaking change for native Bridge++ users.** Rebuild the optional
  wrapper for C ABI 2. `BridgeNativeGaugefield` replaces `BridgeNativeField`.
  Standard Julia `Field_G` conversions are unchanged.
- Limit the wrapper to runtime management and SU(3) gauge fields. Move
  spinor, Wilson and solver support to LatticeDiracOperators.jl.
- Add `Gaugefields.build_bridge` and `Gaugefields.build_bridge_wrapper`
  for unmodified Bridge++ sources and existing builds. Support compiler,
  flag and output directory selection. Preserve caller-owned MPI sessions.
- Add a [Bridge++ guide](optional/bridgepp-c/bridge.md) covering migration,
  builds and field transfers.

## v1.1.17

- Add `BridgeBackend()` and `Gaugefields_4D_Bridge` for four-dimensional
  gauge configurations in standard Bridge++ `Field_G` order. All four
  directions share one halo-free `ComplexF64` host array. Access the array
  with `bridge_buffer` or wrap an existing array with `bridge_gaugefields`.
- Convert between this layout and LatticeMatrices/JACC or legacy fields
  with `to_bridge`, `from_bridge` and `copy_configuration!`. Conversions
  handle the color index order, redistribute blocks when MPI rank mappings
  differ and refresh destination halos. They require no Bridge++ installation.
- Bundle an [optional C wrapper](optional/bridgepp-c/) for Bridge++ 2.1.3
  with build instructions, a linking skill and C tests for the Wilson
  operator and solvers. Package installation does not build the wrapper.
- Add `BridgeContext(lib, U)`, `to_bridge_native` and `copy_bridge!` for
  SU(3) fields on standard CPU, QXS and NVIDIA OpenACC builds. The caller
  supplies the shared library path. Each rank checks the wrapper ABI before
  initialization. Close native fields before closing the context.
- Test array order, ownership, precision conversion and round trips in
  `test/bridge_gaugefields.jl` and on two MPI ranks in
  `test/MPIJACCtest/bridge_gaugefields.jl`. Local validation covers CPU
  and JACC CUDA with one and two ranks. The optional C and Julia checks
  also cover CPU, QXS General and NVIDIA OpenACC wrapper builds.

### Converting gauge fields

Use `BridgeBackend()` to allocate a configuration directly in standard
Bridge++ storage. To convert an existing configuration, use `to_bridge(U)`.
It copies the local interior into a new buffer. The four link fields in
`B` share that buffer, so changes to `raw` affect `B` and leave `U` intact.

```julia
import JACC
JACC.@init_backend
using Gaugefields

U = gauge_configuration((4, 4, 4, 8); start=:hot, seed=17)
B = to_bridge(U)
raw = bridge_buffer(B)              # shares storage with B
@assert B[1][1, 2, 1, 1, 1, 1] == raw[2, 1, 1, 1, 1, 1, 1]
V = similar.(U)
copy_configuration!(V, B)           # copy back and refresh the halo
```

For local site coordinates `x, y, z, t` and direction `μ`, the matrix element
`B[μ][i, j, x, y, z, t]` is stored at `raw[j, i, x, y, z, t, μ]`.
The column index varies fastest. Pass this buffer directly to C functions
that accept standard `Field_G` data. Transposing it again would swap the
color indices. See the [conversion example](examples/bridgepp/conversion.jl)
and the [guide to layout and ownership](docs/src/highlevelapi.md#bridge-standard-gauge-storage).

### Using native Bridge++ fields

The [wrapper directory](optional/bridgepp-c/) contains the C API, build
scripts, tests and a [build and linking skill](optional/bridgepp-c/SKILL.md).
Locate it in an installed copy of Gaugefields with

```julia
using Gaugefields
wrapper = joinpath(pkgdir(Gaugefields), "optional", "bridgepp-c")
```

Build the wrapper against Bridge++ 2.1.3 and pass the path to
`libbridge_c.so` explicitly to `BridgeContext(lib, U)`. The selected
library determines whether the native field uses standard CPU storage,
QXS SIMD tiles or NVIDIA OpenACC device memory. If an older library
lacks `bridge_abi_version()` or reports an ABI other than 1, rebuild it
from the bundled sources.

Use `to_bridge_native(B, ctx)` to create a native field. After updating
`B`, use `copy_bridge!(native, B)` to refresh the C++ copy or
`copy_bridge!(B, native)` to read it back. In distributed runs, use the
same MPI implementation for MPI.jl and the wrapper. All ranks in
`MPI_COMM_WORLD` must call the operations in the same order. See the
[native field example](docs/src/highlevelapi.md#native-bridge-fields)
for initialization and cleanup.

## v1.1.16

- Add MILC version 5 SU(3) configuration I/O (`format=:milc`) for
  `load_configuration`, `load_configuration!`, and `save_configuration`. It uses
  the same host-staged path as NERSC I/O. `test/milc_io.jl` runs on CPU with
  the LatticeMatrices and legacy backends and, through
  `test/MPIJACCtest/milc_io.jl`, on two MPI ranks in CI. Local validation also
  covers the JACC CUDA backend and CUDA with two MPI ranks; GPU CI does not
  run these tests.
- MILC I/O is experimental: each load and save prints a warning, and the load
  warning reports the `reunitarize` setting and the largest deviation from
  unitarity. The allocating loader defaults to `ComplexF64`. The new
  `reunitarize` keyword (default `false`) applies `normalize_U!`, whose SU(3)
  projection is that of MILC `reunit_su3`, after reading, as MILC does in
  double precision. Before modifying the target, apply MILC's four sequential
  deviation checks, including squared row overlap and third-row reconstruction
  error, with its strict 1e-4 threshold.
- The reader accepts both byte orders and site-list (node-dump) files and
  verifies the MILC sum29/sum31 checksums before replacing the target. The
  writer produces files that MILC `reload_serial` accepts, plus the `.info`
  file.
- Add a 2x4x6x8 reference configuration written by the MILC code, with tests
  against MILC's own plaquette, link trace, NERSC checksum, and Polyakov loop,
  a byte-identical rewrite, byte-order and site-list cases, and corrupted files.
- Add regressions for accepted row overlaps, the second-row norm after
  orthogonalization, invalid third rows, strict tolerance boundaries, and
  unchanged targets on failed loads in both Float32 and Float64.

## v1.1.15

- Normalize SU(2) Kennedy-Pendleton updates by `sqrt(detU)`, where `detU`
  is the squared norm of the projected quaternion. This restores unit
  determinant and unitarity; the difference for ordinary SU(2) staples is
  typically at floating-point roundoff level.
- Update the fixed-seed SU(2)/SU(3) reference matrices for the corrected
  normalization. Retain exact RNG-continuation checks and add unitarity and
  determinant checks. Historical output matrix bits are not preserved.
- Detect zero, nonfinite, or singular staples and nonpositive or nonfinite
  sampling strength before division and rejection sampling. Return failure
  without consuming the rejection budget or changing the output link. The
  public CPU wrapper reports an `ArgumentError` with the sampling strength
  and staple norm. No fallback distribution is substituted for a zero staple.
- Keep the shared device-safe failure protocol for CPU and GPU kernels and
  preserve the output link if the final normalization is invalid.
- Add normalization and invalid-input regressions, including NaN, Inf, zero,
  and singular staples. Compare identical Philox site streams across CPU,
  GPU, MPI, and MPI+GPU through JACC.
- Verify complete SU(2)/SU(3) heatbath sweeps against the existing serial
  reference, including Float32 SU(3) and sweep-counter preservation on failure,
  on all four execution modes.

## v1.1.14

- Keep legacy `calc_smearedU` / `apply_smearing_U` results independent of the
  temporary pool, so `back_prop!` and subsequent forward calls preserve every
  returned layer, including one-layer stout configurations.
- Add output-lifetime and pullback regressions against the v1 stout API.

## Previous release highlights

Gaugefields.jl v1.1.13 adds fused JACC gauge fixing from PR #189 for CPU, GPU, MPI, and MPI+GPU and requires LatticeMatrices 1.2.11 to prevent Float32 stout-smearing NaNs.

Gaugefields.jl v1.1.12 preserves Float32 precision and adds checked NERSC configuration I/O for CPU, GPU, MPI, and MPI+GPU fields through JACC.

Gaugefields.jl reached its first stable major release with v1.0.0.

Gaugefields.jl v1.1.11 fixes B-field rectangle forces/gradient flow and shifted-buffer lifetime across serial and LatticeMatrices backends, including legacy evaluation.

Gaugefields.jl v1.1.10 requires the registered LatticeMatrices v1.2.8 or later compatible 1.x release and adds compact B-field storage with optimized JACC multiplication while retaining matrix/legacy modes.

Gaugefields.jl v1.1.9 fixes B-field measurements, wing initialization, and gradient flow, and adds B-aware molecular dynamics while retaining the v1.1.8 evaluation optimizations and legacy mode.

Gaugefields.jl v1.1.7 adds configurable lattice gauge-equivariant neural
networks, learned `LExp` link smearing, Enzyme link/parameter differentiation,
and optional HDF5 + Optimisers training.

Gaugefields.jl v1.1.6 adds fused force projection, link-only stout pullback, and trajectory-level PQP kick fusion.

Gaugefields.jl v1.1.5 adds native APE, stout/EXP, HYP, HEX, and QEX-compatible nHYP smearing, analytic pullbacks, and smeared GaugeAction providers for HMC on LatticeMatrices-backed 4D fields.

Gaugefields.jl v1.1.4 adds an opt-in Grid/Bridge++ momentum normalization to
the MD driver while preserving the historical default.

Gaugefields.jl v1.1.3 adds shared STOUT pullbacks for legacy CUDA and MPI fields, faster serial ILDG loading, and public MPI-safe `normalize_U!`.

Gaugefields.jl v1.1.2 fixes rectangle-stout temporary storage.

Gaugefields.jl v1.1.1 adds Landau and Coulomb gauge fixing, improves
LatticeMatrices updates, and restores fast local-volume ILDG loading.

Gaugefields.jl v1.1.0 made MPI.jl optional while preserving serial, GPU, MPI,
and multi-GPU execution.

### What's fixed in v1.0.3

- Empty `Vector{Union{}}` values now retain Base's normal `similar` behavior
  instead of ambiguously matching every gauge-field-vector specialization.
  This keeps Pkg/TOML operations usable after Gaugefields has been loaded.

### What's fixed in v1.0.1

- Enzyme MD differentiates the underlying LatticeMatrices links directly,
  avoiding Julia 1.12 failures involving composite gauge-field and lazy
  shifted/adjoint wrappers.
- `mul_shifted!`, `mul_shifted_adjoint!`, and `mul_adjoint!` provide clear,
  Enzyme-safe lattice-product operations for custom potentials.
- The Enzyme guide now includes the Julia 1.12-compatible potential contract
  and complete plaquette/HMC examples.

### What's new in v1.0.0

Compared with the previous release, v0.7.3, v1.0.0 adds and stabilizes:

- **A new high-level API** centered on `gauge_configuration`. It returns a
  vector of `Dim` gauge-link fields, uses the LatticeMatrices backend by
  default, and has a default halo width of one.
- **Portable 2D, 3D, and 4D execution** with
  [LatticeMatrices.jl](https://github.com/cometscome/LatticeMatrices.jl) v1.1
  and [JACC.jl](https://github.com/JuliaORNL/JACC.jl), covering threaded CPUs,
  NVIDIA, AMD, and Intel GPUs, MPI domain decomposition, and multi-GPU jobs.
- **Portable update and analysis workflows**, including plaquette and general
  Wilson-loop actions, heatbath and overrelaxation, gradient flow, 4D stout
  smearing, special initial configurations, and configuration I/O.
- **Decomposition-independent random-number streams** for seeded LM hot
  starts, Gaussian momenta, and heatbath updates, with explicit seeds and
  sweep counters for reproducible simulations.
- **A deterministic molecular-dynamics driver** with `QPQ()`, `PQP()`, and
  user-defined integrators, plus optional Enzyme-based action derivatives.
- **A reorganized v1 manual** with four-dimensional examples first, dedicated
  MPI/GPU, randomness, HMC, Enzyme, and Wilson-action guides, and the complete
  historical interface collected on one Legacy API page.

**Upgrading from v0.7:** Existing programs using `Initialize_Gaugefields` and
the historical API remain supported and retain their legacy backend and
defaults. New programs should use `gauge_configuration`, whose default backend
is LatticeMatrices. Gaugefields v1.1 requires LatticeMatrices v1.2 or later;
Enzyme users must add `Enzyme` as a direct dependency. See the
[high-level API](docs/src/highlevelapi.md) and
[Legacy API migration map](docs/src/legacyapi.md#migration-map).

## v1.1.13

- Require LatticeMatrices 1.2.11 or a later compatible 1.x release for the
  Float32 matrix-exponential and kernel-precision fixes used by gauge smearing.
  The registered v1.1.12 package still allowed LatticeMatrices 1.2.8 through
  1.2.10, which can produce NaNs in Float32 SU(3) stout smearing.
- Include the dependency correction merged in PR #193 in a new patch release,
  so package resolution excludes affected LatticeMatrices versions without
  requiring an application-level compatibility override.
- Incorporate PR #189: fuse MPILattice gauge-fixing sums, transformations,
  and convergence residuals into JACC site kernels. Exchange link halos before
  neighbour reads and refresh all link halos before returning, including after
  convergence exits.
- Keep the fused SU(2), SU(3), and general-color projections in the field's
  real precision, avoiding Float64 intermediates for ComplexF32 fields.
- Preserve halo-free gauge fixing through the existing field shifts and MPI
  communication instead of reading beyond the stored core.
- Add common CPU/GPU/MPI regressions for Coulomb and Landau gauge, Float32 and
  Float64, odd local checkerboard extents, spatial/temporal decompositions,
  halo widths zero through two, and gauge-invariant plaquettes. Run the
  distributed regression in the two-rank MPI CI job.

## v1.1.12

- Preserve Float32 arithmetic in general SU(N) Lie-algebra kernels and convert
  portable JLD2 arrays to the destination precision before device transfer.
- Add checked NERSC SU(3) input and output through `format=:nersc`, including
  two-row and full-matrix payloads, IEEE32/IEEE64, and both byte orders.
  Validate the checksum, plaquette, and link trace before modifying a target.
- Support allocating and in-place NERSC loading on the current JACC backend
  and MPI decomposition using collective host staging. Output accepts
  `precision=32|64`, `endian=:big|:little`, and `compressed=true|false`.
- Add precision, smearing, force, MD reversibility, format round-trip,
  cross-format, and malformed-file regressions.
- Document NERSC loading, output options, input validation, and collective
  MPI/JACC usage in the I/O guide, API reference, and four-dimensional tutorial.

## v1.1.11

### B-field rectangle flow and temporary storage

- Keep the Wilson-link product at its original site while multiplying B
  factors. The path coordinates already include the origin; translating
  the accumulated product after each factor incorrectly changed displaced
  rectangle staples, even when every B plane was the identity.
- Evaluate full-matrix B factors by shifting the original plane directly.
  Avoid copying a shifted view back into its own parent, which corrupted
  nontrivial B factors on the serial wing backend.
- Reuse the B-free Wilson-link evaluator's shifted-buffer lifecycle and
  release each full-matrix B shift in a `finally` block. This prevents
  no-wing LatticeMatrices calculations from exhausting the scratch pool
  before garbage collection returns abandoned shifted buffers.
  Also release shifts used by full-matrix B plaquette measurements.
- Apply the fixes to optimized scalar, cached matrix, and `:legacy` modes.
  The legacy option still recomputes geometry and uses full matrices; it
  does not preserve the erroneous rectangle results. No LM changes or
  new dependency version are required.
- Add SU(2)/SU(3) rectangle gradient-flow regressions for serial and
  LatticeMatrices backends, wing/no-wing storage, and all evaluation
  modes. Check identity-B versus B-free flow, action finite differences,
  cross-backend derivatives/flow, unchanged B during flow, in-place B
  updates with reused flow objects, and deterministic scratch release.
  The same tests are included in the two-rank MPI B-field entry point.
- In the matched 4^4, one-step (`eps=0.005`) plaquette + 0.1 rectangle
  comparison, the serial identity-B versus B-free link discrepancy drops
  from `3.4869013748546063e-3` to zero for SU(2), and from approximately
  `2.115994938519e-3` to zero for SU(3). For the same inputs, corrected
  LM and serial derivatives agree exactly; rectangle-flow link differences
  are zero for SU(2) and below `7.4e-14` for SU(3), including nontrivial B
  and serial wing/no-wing modes. These are correctness checks, not timing
  benchmarks or a claim of bitwise agreement across all backends.
- Validation with Julia 1.11.8, registered LM 1.2.8, and JACC 1.4.0:
  the existing serial B suite passes 817 checks; an additional tflux/tloop,
  real/complex-coefficient repeated-flow probe passes 512 checks. The new
  regression suite `test/Btest/gradientflow_regressions.jl`
  passes 722 checks in serial and 722 on each of two MPI ranks, including
  360 identity-factor/scratch/measurement checks with scratch capacity
  capped at 8. The existing MPI B suite also passes 879 checks per rank.
  GPU hardware validation has not been rerun for this GF correction.

## v1.1.10

### Compact LatticeMatrices B fields

- Require the registered LatticeMatrices v1.2.8 or a later compatible 1.x
  release (`[compat] LatticeMatrices = "1.2.8"`). No local LM development
  checkout is required. [Official main](https://github.com/cometscome/LatticeMatrices.jl/blob/main/Project.toml)
  and [General registration](https://github.com/JuliaRegistries/General/blob/master/L/LatticeMatrices/Versions.toml) were verified
  on 2026-09-26; v1.2.8 has registry tree hash
  `45a315c22ce4f5a4aecbc8c831f21f1fdf50cf1a`.
- Use six independent `ScaledIdentityLattice` planes when initializing
  LatticeMatrices-backed tflux/tloop fields. Each plane stores one complex
  coefficient per site, not an NC×NC diagonal matrix. Scalar shifts and halo
  exchanges therefore move only the coefficient field. Serial legacy
  gauge-field backends are unchanged.
- Preserve `Initialize_Bfields`, B-dependent action/force/flow/MD APIs,
  `similar(B)`, and full/parity `substitute_U!` updates. Add
  `bfield_storage=:matrix` to retain matrix storage explicitly; `:legacy`
  and `use_center_fastpath=false` also select matrix storage automatically.
  Explicit `:scalar` checks backend/API/evaluation compatibility.
- Keep `B[mu,nu]` as an authoritative mutable matrix compatibility access:
  requested planes expand lazily and subsequent evaluation uses matrices.
  `get_Bplane` instead exposes the compact identity field; `get_Bphase`
  exposes its 1×1 scalar backing. Mixing live native references with mutable
  matrix access raises an error instead of allowing stale representations.
- Scalar plaquette measurement does not materialize B planes. Cache only
  geometry, never B values, so in-place coefficient updates remain visible.
- Use the released LM scalar multiplication that reuses each site's
  linear array indices across its color components. This removes the initial
  standalone CPU slowdown without changing B storage, cached geometry, or
  the supported matrix/legacy choices. Multiplication executes through JACC;
  LM selects its component-wise kernel for JACC's CUDA backend and its
  site-wise kernel for Threads and other backends.
- LatticeMatrices v1.2.8 fixes aliasing in halo-backed shifted
  copies. This corrects previously erroneous wing-backed rectangle forces;
  matrix and compact evaluations are compared after that correction, not
  against the erroneous old wing results. Legacy mode retains bug fixes.

### Validation

- Validate GF v1.1.10 with registry-installed LM v1.2.8 and JACC v1.4.0
  on Julia 1.11.8. The test environment has no LM path/repository override;
  its installed tree hash matches the registered release.
- MPI two-rank execution passes 879 checks per rank: four workflow checks
  plus 875 focused B-field checks:
  529 path/action/force comparisons, 42 wing-versus-halo-free comparisons,
  and 304 storage/compatibility checks. These cover SU(2)/SU(3)/SU(4),
  scalar updates without rebuilding geometry, and Float32/Float64 storage.
  Comparisons use precision-appropriate tolerances; this is not a promise
  of bitwise equality for every backend or operation.
- Compact-storage tests are now unconditional: the required released LM API
  must be present instead of silently skipping tests on older LM versions.
  Include the B-field workflow and compact-storage regressions in two-rank CI.
  Serial execution passes 1,213 checks: 304 compact-storage, 613 physical
  invariants, 200 B regressions, and 96 LM-compatibility checks.
  The manual builds successfully. GPU hardware execution
  has not been validated for the new storage in this run.
- For SU(3), a compact plane uses 1/9 as many component elements. Six
  independent scalar planes instead of twelve oriented matrix planes give
  1/18 for the whole B field, excluding metadata, evaluation workspaces, and
  any compatibility matrices explicitly materialized by the caller.

### Performance

On an Intel Xeon Gold 6526Y, Julia 1.11.8, registered LM v1.2.8,
JACC v1.4.0 with one CPU thread, SU(3),
ComplexF64, 4^4 sites and `NDW=1`, the following are median microseconds
over 31 warmed-up calls, interleaved in randomized order. Both modes cache
path geometry. The baseline is
matrix storage with the shifted-copy bug fixed, not the erroneous old wing
implementation. The mixed action uses plaquette/rectangle coefficients
0.7/-0.13; the force is one direction.

| Operation | Matrix storage | Scalar storage | Speedup | Maximum difference |
| --- | ---: | ---: | ---: | ---: |
| B plaquette | 909.584 | 127.965 | 7.11x | 0.0 |
| B rectangle | 2218.083 | 136.670 | 16.23x | 0.0 |
| Mixed action | 57526.756 | 18899.946 | 3.04x | 0.0 |
| Mixed force, mu=1 | 44318.728 | 14214.097 | 3.12x | 0.0 |

Reproduce with `test/MPIJACCtest/benchmark_bfields_storage.jl` in an
environment using this Gaugefields checkout and registered LatticeMatrices
v1.2.8. These are end-to-end CPU measurements, not GPU/MPI timing claims.
LM v1.2.8 separately documents the fix for the initial standalone scalar
slowdown, its CPU/GPU multiplication benchmarks, and bitwise comparisons
against the initial scalar kernel in its
[release notes](https://github.com/cometscome/LatticeMatrices.jl/blob/main/CHANGES.md).
Those LM primitive measurements are not end-to-end GF GPU validation.

## v1.1.9

### B-field correctness fixes

- Fix `calculate_Plaquette(U, B, ...)` overwriting physical U links while
  constructing a staple. Use a separate scratch field, reused for all four
  directions. Also correct the reverse-orientation factor: the stored lower
  triangle is `-B[ν, μ]`, not the group-valued reversed plaquette factor.
  Measurements now agree with an independent site-by-site definition and
  half the real unit-coefficient action containing both loop orientations.
- Import the existing serial wing `tflux` and `tloop` constructors so B
  initialization with `NDW > 0` no longer raises an undefined-name error.
- Connect `flow!(U, B, Gradientflow(...))` to a working B-dependent
  plaquette force. Both work-pool and work-array entry points now include B
  and use sufficient scratch fields; unsupported non-plaquette requests
  raise an explanatory error instead of accessing undefined variables.
  Regression tests compare the flow with `Gradientflow_general_Bfields`
  and verify the zero-flux limit against ordinary flow.
- Add `BfieldGaugeAction(action, B)` and `md_driver(U, action, B; ...)` to
  include B in both the MD potential and U force. The provider retains a
  reference to B and observes in-place B updates. It does not integrate B
  or implement a B proposal/acceptance algorithm. A plain `GaugeAction`
  still requires explicit B arguments; its constructor does not retain B.
- Add regression tests for SU(2)/SU(3), serial no-wing/wing fields, tflux/
  tloop initialization, non-mutating repeated measurements, identity links,
  zero flux, MD potential and force, B replacement, and PQP/QPQ reversibility.
  All 200 new checks pass, as do 613 existing B-field physical-invariant
  checks, 104 MD checks, and four dynamical-B sample checks. The manual builds
  successfully. These new B-field fixes were tested on serial CPU fields;
  MPI and GPU execution were not validated in this run.
- Recheck saved SU(2)/SU(3)/SU(4) Wilson-path, action, and force results,
  including B replacement: they remain bitwise unchanged by these fixes.
- These fixes apply to all evaluation modes. The bitwise-equivalence and
  speed comparisons below concern the Wilson-path/action/force evaluator;
  they do not promise reproduction of the old erroneous measurement or
  trajectories perturbed by that measurement.

## v1.1.8

### Higher-form B-field evaluation

- Cache the B-field geometry of each `Wilsonline`: its origin, link
  directions, adjoint flags, and coordinates. Repeated action and force
  evaluations no longer reconstruct the same path after every U update. The
  cache contains no U or B values, so dynamical changes to either field do not
  require invalidation.
- For center-valued fields `B_{μν}(x) = z_{μν}(x) I` on the serial
  no-wing CPU backend, read the current center phase directly and multiply
  every U component by that scalar. This avoids shifted full B matrices and
  color-matrix multiplication. MPI/JACC and other field types retain the
  generic full-matrix implementation.
- Keep all evaluation methods selectable through `Initialize_Bfields`.
  The default uses cached geometry and the center-phase fast path;
  `use_center_fastpath=false` retains cached geometry but uses full matrices;
  `bfield_evaluation=:legacy` reproduces the pre-v1.1.8 calculation by
  recomputing the path for every link and using full-matrix multiplication.
- Preserve the selected mode through `similar(B)` and B-value replacement.
  Fix the dynamical-B sample so that a proposed flux is copied into the
  existing B object rather than assigned only to a local variable.

### Validation and performance

- Compare v1.1.8 with the v1.1.7 implementation for SU(2), SU(3), and SU(4).
  All 36 plaquette/rectangle paths, plaquette and mixed actions, all four force
  directions, and the same calculations after changing B agree bit for bit;
  every observed maximum absolute difference is `0.0`. The explicit
  `:legacy` mode is also bitwise identical to v1.1.7 and keeps its path cache
  empty.
- On a representative single-thread Julia 1.11.8 benchmark with a `4^4`
  SU(2) lattice, the median times changed as follows. These are local
  measurements and absolute timings are machine-dependent.

  | Calculation | v1.1.7 | v1.1.8 default | Speedup |
  |---|---:|---:|---:|
  | B plaquette path | 284.097 μs | 13.860 μs | 20.50x |
  | B rectangle path | 398.969 μs | 22.130 μs | 18.03x |
  | Plaquette action | 2607.857 μs | 1130.663 μs | 2.31x |
  | Plaquette + rectangle action | 12121.430 μs | 4667.867 μs | 2.60x |
  | Mixed-action force, direction 1 | 9009.696 μs | 3086.546 μs | 2.92x |

  Allocated bytes decreased by 86--87% for isolated B paths and by 56--61%
  for the measured complete action and force calls.

## v1.1.7

### Lattice gauge-equivariant neural networks

- Add `Gaugefields.LCNN` with plaquette input features, configurable sequential
  `LCB` stacks, real gauge-invariant `Trace` readouts, and `LExp` link-update
  heads. Public constructors infer dimension and backend from `U`, support 2D,
  3D, and 4D SU(N) fields, and expose every real trainable parameter in a
  nested `NamedTuple`.
- Add a direct LuxCore adapter while keeping model execution independent of
  full Lux. Layer count, channel widths, transport kernel, dilation, shift
  directions, identity channels, adjoint channels, scalar reduction, and
  parameter initialization remain explicit Julia configuration.
- Integrate models ending in `LExp` with the ordinary `smear` interface.
  Feature-only models remain distinct from link smearing, and scalar
  `LCNNAction` models remain distinct from both.

### Differentiation and training

- Add Enzyme reverse rules at the JACC/LatticeMatrices plaquette, transport,
  bilinear, trace, Lie projection, and exponential boundaries. Scalar models
  provide complete parameter gradients and `dS/dU`; link-valued models provide
  link and parameter vector--Jacobian products, including recorded
  `calcdSdU=true` smearing calls.
- Add optional HDF5 dataset loading and Enzyme + Optimisers training with
  site-local MSE, minibatch accumulation, AdamW or PyTorch-compatible AMSGrad,
  validation early stopping, and restoration of the best parameters. LuxCore
  is a direct lightweight dependency; HDF5, Enzyme, and Optimisers remain
  optional extensions.

### Reproduction and validation

- Reproduce the Favoni--Ipp--Müller--Schuh 2D SU(2) 1 by 2 Wilson-loop model,
  distinguishing the 35-parameter arXiv-table convention from the
  47-parameter released-PRL-checkpoint convention. Add portable NPZ checkpoint
  loading, export helpers, and frozen official-PyTorch outputs without making
  Python part of the Julia test suite.
- Check intermediate gauge equivariance, scalar invariance, translations,
  known Wilson loops, finite-difference gradients, Float32/Float64, SU(2),
  SU(3), 2D, and 4D. Opt-in backend tests cover CUDA and MPI execution.
- Require LatticeMatrices v1.2.7 for the corresponding JACC and Enzyme
  coefficient-gradient primitives.

## v1.1.6

### Force and smearing performance

- Add `Traceless_antihermitian_product_add!` and use it in gauge-action,
  smeared-action, gradient-flow, and compatibility force paths. Modern
  LatticeMatrices-backed fields fuse the product and projection into one
  kernel; legacy serial and nowing fields retain the established two-stage
  calculation through a workspace-backed fallback.
- Add a link-only `back_prop!` mode for molecular dynamics. The STOUT
  specialization skips the unused smearing-parameter derivative while
  preserving the link cotangent exactly; other layer types fall back to their
  complete pullback.
- Forward `numtemps` through the vector form of `CovNeuralnet` so callers can
  size the reusable temporary pool consistently with the scalar-field form.

### Molecular-dynamics integration

- Combine adjacent half momentum kicks at boundaries between trajectory-level
  `PQP` steps, reducing force calls from `2N` to `N+1` without changing the
  discrete trajectory. Apply the same optimization to the slow-force part of
  a `SextonWeingarten` integrator with `PQP` ordering; custom integrators keep
  the original step loop.

### Validation and performance

- Compare full and link-only STOUT pullbacks, fused and separate projections
  for SU(2), SU(3), and SU(4), and optimized/reference PQP trajectories.
- On an otherwise idle NVIDIA H100 NVL, a six-layer STOUT pullback is 1.14x
  faster. A 32-step `16^4` SU(3) Wilson-gauge PQP trajectory is 2.11x faster,
  with maximum link and momentum differences of `3.51e-16` and `7.99e-15`.

## v1.1.5

### Native UV smearing and analytic HMC

- Add the common `NativeLinkSmearing` interface with `StoutSmearing`
  (`EXPSmearing`), `HEXSmearing`, `APESmearing`, and `HYPSmearing` alongside
  `NHYPSmearing`. Each specification supports complete-step iteration and
  the allocating/preallocated `link_smear`, `link_smear!`,
  `link_smear_pullback`, and `link_smear_pullback!` APIs.
- Make APE/HYP `projection=:max_retr` the default for Bridge++ compatibility,
  with configurable iteration limit and convergence tolerance. Add
  `projection=:polar` as the explicit differentiable choice; stout/EXP, HEX,
  nHYP, and polar APE/HYP provide analytic pullbacks, while MaxReTr pullback
  requests fail explicitly.
- Extend the high-level `smear` API to every native specification and add the
  `stout_link_smearing`, `exp_smearing`, `hex_smearing`, `ape_smearing`, and
  `hyp_smearing` builders. The existing arbitrary-loop `stout_smearing`
  compatibility API is unchanged.
- Add `SmearedGaugeAction` for evaluating any analytically smeared gauge
  action and pulling its force back to the thin links. APE/HYP molecular
  dynamics requires `projection=:polar` and is rejected at construction when
  the default MaxReTr choice is used.
- Require LatticeMatrices v1.2.5. Its external comparisons agree with
  Bridge++ 2.1.3 for APE, HYP, and HEX to maximum absolute differences
  `1.78e-15`, `1.78e-15`, and `4.85e-12`; stout forward and pullback agree
  with QEX to `5.90e-16` and `1.89e-15`.

### Normalized HYP smearing

- Add `NHYPSmearing` and the `nhyp_smearing(U; alpha_outer,
  alpha_middle, alpha_inner)` builder for QEX-compatible normalized HYP
  smearing. QEX's `(alpha1, alpha2, alpha3)` coefficient order corresponds to
  `(alpha_inner, alpha_middle, alpha_outer)`.
- Add allocating and preallocated interfaces through `nhyp_smear` and
  `nhyp_smear!`. The existing high-level `smear` API accepts an
  `NHYPSmearing`; `record=true` returns the smeared configuration together
  with the cache required by the reverse pass.
- Add `NHYPSmearingCache` as the Gaugefields wrapper around
  LatticeMatrices' reusable nHYP workspace. It retains the three-level
  forward intermediates, detects thin links changed after the forward pass,
  and controls allocations across repeated HMC trajectories.
- Add allocating and preallocated analytic reverse passes through
  `nhyp_pullback` and `nhyp_pullback!`. They return the unconstrained
  thin-link cotangent; projection onto the gauge Lie algebra remains the HMC
  integrator's responsibility.
- Add `NHYPSmearedGaugeAction`, an `md_driver` action provider that evaluates
  a `GaugeAction` on nHYP-smeared links, converts its raw matrix derivative to
  the LatticeMatrices cotangent convention, pulls it back to the thin links,
  and performs the standard traceless anti-Hermitian force projection. Its
  workspace reuses the smeared configuration, nHYP cache, cotangents, and
  force temporaries across trajectories.
- Restrict this interface to four-link, four-dimensional
  `Gaugefields_4D_MPILattice` configurations with `NDW >= 1`. Legacy storage
  and non-4D fields fail with an explicit `ArgumentError`. CPU, MPI, and GPU
  execution are delegated to LatticeMatrices and JACC without copying links
  through host storage.
- Use the LatticeMatrices v1.2.5 native smearing kernels; nHYP itself remains
  compatible with the v1.2.4 definition and coefficient convention.

### Validation

- Compare the Gaugefields allocating, preallocated, high-level, and pullback
  APIs with direct LatticeMatrices results on fixed-seed hot SU(3) fields.
  The serial wrapper suite passes 34/34 tests with one and four CPU threads.
- Compare two-rank MPI forward and pullback results with an undecomposed
  calculation of the same global hot field; all eight distributed checks
  pass on both ranks.
- Run the complete wrapper suite on an NVIDIA H100 NVL (compute capability
  9.0). The input, smeared output, and pullback output remain
  `CuArray{ComplexF64}` throughout, and all 34 tests pass.
- Check the nHYP MD provider against the ordinary `GaugeAction` potential and
  force at zero smearing coefficients, then evolve a fixed-seed hot SU(3)
  field and verify finite Hamiltonian diagnostics and forward/backward
  reversibility. On CPU, halving the QPQ step from 1/100 to 1/200 and 1/400
  reduces `|delta_hamiltonian|` from `1.60e-4` to `3.95e-5` and `9.85e-6`,
  respectively, as expected for a second-order integrator.
- Run the hot-field nHYP MD trajectory on an NVIDIA H100 NVL. A four-step
  trajectory gives `delta_hamiltonian = -3.95e-5`; the forward/backward link
  and momentum errors are `1.11e-15` and `8.88e-16`, and the thin links,
  smeared links, and pullback fields all remain in `CuArray{ComplexF64}`
  storage.
- Pass 39 native-smearing wrapper checks and four finite-difference gauge
  action force checks for stout/EXP, HEX, polar APE, and polar HYP on CPU.

## v1.1.4

### Molecular dynamics

- Add the backend-neutral `momentum_denominator` keyword to `md_driver`. The
  kinetic term is `p*p/(2*momentum_denominator)`, and all momentum kicks,
  including grouped Sexton--Weingarten kicks, use the same denominator.
- Keep the default denominator at one for exact compatibility with the
  historical Gaugefields/LTK convention. A denominator of two together with
  Gaussian coefficient width `sqrt(2)` implements the Grid/Bridge++
  convention without CPU, MPI, or GPU-specific branches.
- Verify that the two conventions give identical discrete MD trajectories,
  momenta, Hamiltonians, and `delta_hamiltonian` after the corresponding
  `1/sqrt(2)` MD-time conversion.

## v1.1.3

### Stout smearing

- Add the public `construct_Λmatrix_forSTOUT!` compatibility API for legacy
  direct-CUDA accelerator and `Gaugefields_4D_MPILattice` fields. The wrappers
  reuse the active `calc_dSdQ!`/`calc_dSdΩ!` pullback path, including
  LatticeMatrices' matrix-exponential pullback, instead of maintaining a
  separate SU(3) derivative implementation.
- Correct the legacy accelerator matrix-exponential pullback at `Q = 0`, where
  the Frechet derivative is the identity map and must copy the incoming
  cotangent.

### Configuration I/O

- Add a bulk ILDG loader for `Gaugefields_4D_nowing` that uses the existing
  contiguous local-volume reader and avoids an extra permuted allocation,
  while preserving the generic scalar fallback for fields with wings or
  halos.

### Normalization

- Export `normalize_U!` from the public API and add a
  `Gaugefields_4D_MPILattice` wrapper that normalizes its LatticeMatrices
  storage and refreshes the wing/halo data.

### Validation

- Compare the legacy CUDA STOUT pullback with its CPU implementation for zero
  and nonzero `Q` in `ComplexF64` and `ComplexF32`, including direct execution
  on an NVIDIA H100.

## v1.1.2

### Stout smearing

- Release materialized wider-than-halo shifts immediately in the stout
  pullback, preventing the temporary-field pool from growing on every force
  evaluation when rectangular loops are used.

## v1.1.1

### Gauge fixing

- Add `gaugefixing!` for four-dimensional Landau (`D_fix=4`) and Coulomb
  (`D_fix=3`) gauge fixing, with Los Alamos and steepest-descent checkerboard
  updates, overrelaxation, residual-based stopping, and configurable minimum
  iteration counts.
- Provide shared gauge-fixing diagnostics for the normalized link trace and
  gauge-condition residual, while preserving the plaquette under gauge
  transformations.
- Use generic SU(N) normalization on the LatticeMatrices backend, including
  tested SU(4) support, and preserve component precision on the portable
  `ComplexF32` path.
- Support LatticeMatrices, serial nowing, portable JACC accelerator, and
  deprecated MPI storage paths while retaining the optional direct-CUDA
  implementation for legacy CUDA storage.
- Correct the SU(3) projection used by the deprecated nowing-MPI
  normalization path.

### Portable update performance

- Require LatticeMatrices v1.2.1 and use its concrete, Adapt-compatible
  mutating-kernel launcher in heatbath and overrelaxation updates. This removes
  the per-site argument boxing seen on the JACC Threads backend without adding
  CUDA-, AMDGPU-, oneAPI-, or Threads-specific branches.
- Specialize four-dimensional LatticeMatrices even/odd Wilson-line evaluation
  so accumulated products stay in reusable ping-pong fields. Intermediate
  products no longer trigger repeated whole-field copies and eager halo
  exchanges; halo synchronization remains lazy and is performed when a later
  shifted read actually needs it.
- In one-thread CPU benchmarks, the LatticeMatrices backend is 4--38% faster
  than `Gaugefields.LegacyBackend()` across SU(2)/SU(3) heatbath, heatbath with
  overrelaxation, and gauge-only HMC cases. See the LatticeQCD benchmark record
  for the full conditions and allocation counts.

### Configuration I/O

- Restore fast ILDG loading for LatticeMatrices and deprecated nowing-MPI
  fields by coalescing per-site seeks and reads into maximal contiguous local
  blocks, using bounded chunks without reverting to full-volume reads on every
  MPI rank.

### Validation

- Add deterministic Landau and Coulomb trajectories, including a converged
  8^4 Coulomb regression with gauge functional `0.6755459192810215` for the
  documented seed and parameters.
- Check gauge-fixing agreement between LatticeMatrices and the serial, JACC
  accelerator, and deprecated MPI implementations, including one- and
  two-rank MPI domain decompositions.
- Test SU(N) unitarity and unit determinant, plaquette preservation,
  convergence behavior, input validation, Float32 execution, and the optional
  direct-CUDA path.
- Compare complete SU(2) and SU(3) heatbath sweeps element by element with the
  legacy storage implementation while sharing identical site-based random
  streams. Add both comparisons to the two-rank MPI CI job.
- Verify the optimized SU(3) heatbath path on an NVIDIA H100. After 13 seeded
  sweeps, CPU and CUDA both give the same normalized plaquette,
  `0.5589393945177883`.
- Cover ILDG local-volume reads for Float32 and Float64 payloads with x-, y-,
  z-, and t-direction process decompositions.

## v1.1.0

### Optional MPI support

- Move MPI.jl from a required dependency to a weak dependency and load the
  communicator implementation through a package extension.
- Use `LatticeMatrices.SerialCommunicator` when MPI is not loaded, so serial
  CPU and single-GPU applications can install and run Gaugefields without
  MPI.jl.
- Initialize MPI lazily when the first MPI-backed field is constructed, matching
  the historical portable API while keeping `using Gaugefields` side-effect
  free. Applications may still call `MPI.Init(...)` first to select custom
  initialization options; Gaugefields never finalizes MPI.
- Allow one-process applications to choose between the MPI path and the serial
  path by passing `MPI.COMM_WORLD` or `SerialCommunicator()`.
- Keep portable field wrappers concrete in 2D, 3D, and 4D so communicator
  selection happens at construction and does not add dynamic dispatch to hot
  lattice kernels.
- Keep deprecated MPI type names available for downstream compatibility
  without importing MPI.jl, and activate their MPI-dependent constructors only
  after MPI.jl is loaded. Keep these removal-bound implementations isolated
  under `ext/deprecated/mpi/`, separate from the supported MPI extension.

### Compatibility and tests

- Require LatticeMatrices v1.2 or later.
- Add clean-environment serial coverage with no MPI installation, lazy MPI
  lifecycle coverage, and one- and two-rank MPI tests.

## v1.0.5

### Molecular dynamics

- Add type-stable `MDActionSet` composition and named `MDForceGroup` updates
  for independently implemented action providers.
- Add the two-time-scale `SextonWeingarten` integrator with QPQ and PQP
  orderings, runtime-configurable fast substeps, and constructor validation.
- Cover summed potentials and forces, force scheduling, reversibility, and MPI
  domain decomposition in the MD tests.
- Preserve the real component precision of the gauge field in MD trajectory
  lengths, step sizes, and built-in integrator coefficients.

### High-level API

- Add allocation-free `gaussian_momenta!` refresh and semantic
  `copy_configuration`/`copy_configuration!` snapshot operations.
- Accept explicit MPI communicators in `gauge_configuration` and add automatic
  process-grid selection based on lattice divisibility and surface-to-volume
  cost.
- Preserve `Float32` step sizes in the standard and general gradient-flow
  drivers.

### Configuration I/O

- Store high-level JLD2 checkpoints as backend-independent global link arrays.
  Rank 0 gathers and writes distributed CPU/GPU fields, and loading may use a
  different process grid, device backend, or floating-point precision.
- Generate and clean unique ILDG save temporaries automatically, and propagate
  root packing failures collectively instead of leaving non-root ranks stuck
  at a barrier.

### Tests

- Skip CLIME-backed ILDG I/O tests on Windows until the upstream binary-mode
  handling is fixed, while retaining ILDG coverage on Linux and macOS.

### Documentation

- Document complete HMC loops for both the traditional composition of
  elementary updates and the reusable MD driver.

## v1.0.4

### ILDG I/O

- Read and write both ILDG 32-bit and 64-bit floating-point payloads correctly,
  using the precision declared in the `ildg-format` metadata.
- Add `precision=:field`, `precision=32`, and `precision=64` to
  `save_binarydata`; `:field` preserves the gauge field's component precision.
- Emit ILDG v1.2 XML metadata with the required namespace and record ordering,
  and store the binary payload in big-endian byte order.
- Update the CLIME_jll command invocation and ensure that opened files and
  temporary resources are closed reliably.

### MPI and GPU correctness

- Restrict LIME extraction and packing to the MPI root rank, use the gauge
  field's communicator instead of assuming `MPI.COMM_WORLD`, and share unique
  temporary payload paths safely across ranks.
- Synchronize direct JACC/GPU writes, mark lattice data as modified, and refresh
  halo regions after loading a configuration.

### Tests

- Add 32-bit and 64-bit ILDG round-trip and metadata tests on CPU, MPI domain
  decompositions, and GPU/JACC backends.
- Add regression coverage for portable element types, halo epochs, and
  long-distance shifted-field operations.
