# Opt-in builds only. Neither installation nor BridgeContext invokes Make.
wrapper_dir() = joinpath(pkgdir(@__MODULE__), "optional", "bridgepp-c")

function build_paths(backend, root)
    backend in (:cpu, :qxs, Symbol("qxs-acle"), :gpu) ||
        throw(ArgumentError("expected :cpu, :qxs, Symbol(\"qxs-acle\") or :gpu"))
    path = isnothing(root) ? mktempdir(; cleanup=false) : abspath(root)
    check_make_path(path)
    return path, joinpath(path, string(backend))
end

function check_make_path(path)
    !occursin(r"^[\p{L}\p{N}_./+@,-]+$", path) &&
        throw(ArgumentError("choose a path without whitespace or Make metacharacters: $path"))
    return path
end

"""
    Gaugefields.build_bridge(source; backend=:cpu, jobs=12, build_root=nothing,
                             gpu_arch="cc90", cxx=nothing, cxxflags=nothing)

Build the unmodified Bridge++ archive in a fresh directory and return its
absolute build path. The input source tree is read only. A default temporary
directory persists after Julia exits. Reuse the returned path with
`build_bridge_wrapper` for subsequent wrapper builds.

Use `cxx` for an MPI C++ compiler name or path. A space-separated `cxxflags`
string replaces the backend defaults, including the GPU architecture flags.
Include the required threading and accelerator options. The build adds
`-fPIC` if absent. Both wrappers reuse the settings recorded in `make.inc`.
"""
function build_bridge(source::AbstractString; backend::Symbol=:cpu, jobs::Integer=12,
                      build_root=nothing, gpu_arch::AbstractString="cc90",
                      cxx::Union{Nothing,AbstractString}=nothing,
                      cxxflags::Union{Nothing,AbstractString}=nothing)
    isfile(joinpath(source, "src", "Makefile")) ||
        throw(ArgumentError("expected a Bridge++ source directory: $source"))
    jobs > 0 || throw(ArgumentError("jobs must be positive"))
    occursin(r"^[a-zA-Z0-9_,.-]+$", gpu_arch) || throw(ArgumentError("invalid gpu_arch"))
    compiler = ""
    if !isnothing(cxx)
        exe = Sys.which(cxx)
        isnothing(exe) && throw(ArgumentError("C++ compiler not found: $cxx"))
        # Preserve MPI driver symlinks. The executable name selects the language.
        compiler = check_make_path(abspath(exe))
    end
    flags = ""
    if !isnothing(cxxflags)
        flags = strip(cxxflags)
        occursin(r"^[-\p{L}\p{N}_./+@,:= ]+\z", flags) ||
            throw(ArgumentError("expected space-separated cxxflags without shell or Make syntax"))
    end
    root, dir = build_paths(backend, build_root)
    stage = joinpath(dir, "upstream")
    ispath(stage) && throw(ArgumentError("choose a fresh build_root or reuse $stage/build"))
    src = check_make_path(realpath(source))
    gf = check_make_path(wrapper_dir())
    run(`make -C $gf bridge BRIDGE_BUILD= BRIDGE_SOURCE=$src BUILD_ROOT=$root
         BACKEND=$backend JOBS=$jobs GPU_ARCH=$gpu_arch
         BRIDGE_CXX=$compiler BRIDGE_CXXFLAGS=$flags`)
    return joinpath(stage, "build")
end

function build_wrapper(wrapper, library, bridge; backend::Symbol=:cpu, build_root=nothing)
    for name in ("libbridge.a", "make.inc", "include/bridge")
        ispath(joinpath(bridge, name)) || throw(ArgumentError("missing $name in $bridge"))
    end
    archive_dir = check_make_path(realpath(bridge))
    root, dir = build_paths(backend, build_root)
    gf = check_make_path(wrapper_dir())
    check_make_path(wrapper)
    run(`make -C $wrapper wrapper GF_WRAPPER=$gf BRIDGE_BUILD=$archive_dir
         BUILD_ROOT=$root BACKEND=$backend`)
    return realpath(joinpath(dir, library))
end

"""
    Gaugefields.build_bridge_wrapper(bridge; backend=:cpu, build_root=nothing)

Link the gauge-only C wrapper against an existing position-independent
Bridge++ build. Return the absolute path to libbridge_c.so for BridgeContext.
Use LatticeDiracOperators.build_bridge_wrapper for fermion calculations.
"""
build_bridge_wrapper(bridge::AbstractString; kwargs...) =
    build_wrapper(wrapper_dir(), "libbridge_c.so", bridge; kwargs...)
