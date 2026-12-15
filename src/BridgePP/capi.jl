# Keep in sync with BRIDGE_ABI_VERSION in optional/bridgepp-c/include/bridge_c.h.
const ABI_VERSION = 1

# Only the caller's explicit file may supply the C API. In particular, a
# relative filename must never trigger a search of the system library path.
function open_library(library, comm, initialize)
    path = abspath(library)
    handle = C_NULL
    failure = nothing
    try
        isempty(strip(library)) && throw(ArgumentError("a Bridge++ shared library path is required"))
        isfile(path) || throw(ArgumentError("Bridge++ shared library file not found: $path"))
        # MPI and accelerator runtimes may retain callbacks until process exit.
        flags = Libdl.RTLD_LAZY | Libdl.RTLD_LOCAL | Libdl.RTLD_NODELETE
        handle = Libdl.dlopen(path, flags)
        query = Libdl.dlsym(handle, :bridge_abi_version; throw_error=false)
        isnothing(query) && throw(ArgumentError(
            "$path lacks bridge_abi_version. Rebuild the wrapper from optional/bridgepp-c."))
        version = ccall(query, Cint, ())
        version == ABI_VERSION || throw(ArgumentError(
            "Bridge++ wrapper ABI $version in $path, expected $ABI_VERSION. Rebuild the wrapper from optional/bridgepp-c."))
        for name in (:bridge_field_create, :bridge_field_destroy, :bridge_field_write,
                     :bridge_field_read, :bridge_local_geometry, :bridge_shutdown)
            Libdl.dlsym(handle, name)
        end
        initialize && Libdl.dlsym(handle, :bridge_init)
    catch err
        failure = err
    end
    # Do not enter bridge_init if a peer failed to load its local library.
    if !iszero(Communication.allreduce_sum(Int(failure !== nothing), comm))
        handle == C_NULL || Libdl.dlclose(handle)
        failure === nothing && error("another rank could not load the Bridge++ C wrapper")
        throw(failure)
    end
    return path, handle
end

function symbol(ctx, name)
    isopen(ctx) || throw(ArgumentError("closed Bridge++ context"))
    return Libdl.dlsym(ctx.library, name)
end

function check_status(rc, operation)
    iszero(rc) || error("Bridge++ $operation failed with status $rc")
    return nothing
end

function initialize_runtime(ctx, dims, grid)
    rc = ccall(symbol(ctx, :bridge_init), Cint, (Ptr{Cint}, Ptr{Cint}), dims, grid)
    # The wrapper can start MPI before reporting invalid geometry.
    if rc == 1 || rc == 4
        ccall(symbol(ctx, :bridge_shutdown), Cint, ())
    end
    check_status(rc, :bridge_init)
end

function local_geometry(ctx)
    pn, origin = Vector{Cint}(undef, 4), Vector{Cint}(undef, 4)
    rc = ccall(symbol(ctx, :bridge_local_geometry), Cint,
               (Ptr{Cint}, Ptr{Cint}), pn, origin)
    check_status(rc, :bridge_local_geometry)
    return Tuple(pn), Tuple(origin)
end

function shutdown(ctx)
    rc = ccall(symbol(ctx, :bridge_shutdown), Cint, ())
    check_status(rc, :bridge_shutdown)
end

function create_field(ctx, kind, data)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    rc = ccall(symbol(ctx, :bridge_field_create), Cint,
        (Ref{Ptr{Cvoid}}, Cint, Ptr{ComplexF64}, Csize_t),
        out, kind == :gauge ? 1 : 2, data, sizeof(data))
    check_status(rc, :bridge_field_create)
    ctx.handles += 1
    return out[]
end

function transfer_field!(ctx, operation, handle, data)
    rc = ccall(symbol(ctx, operation), Cint, (Ptr{Cvoid}, Ptr{ComplexF64}, Csize_t),
               handle, data, sizeof(data))
    check_status(rc, operation)
end

function destroy_field(ctx, handle)
    rc = ccall(symbol(ctx, :bridge_field_destroy), Cint, (Ptr{Cvoid},), handle)
    check_status(rc, :bridge_field_destroy)
    ctx.handles -= 1
end

# Match BridgeMethod and BridgeSolverOptions in bridge_c.h. Resolve the
# solver API on demand so a field-only wrapper remains usable.
const solver_methods = (:BiCGStab, :CGNR, :CGNE, :GMRES, :BiCGStab_L,
                        :BiCGStab_DS_L, :BiCGStab_IDS_L, :BiCGStab_real, :FBiCGStab)
method_id(name) = Cint(something(findfirst(isequal(name), solver_methods), 0) - 1)
count_arg(n) = n isa Integer && 0 <= n <= typemax(Cint) ? Cint(n) : Cint(-1)

struct SolverOptions
    method::Cint
    preconditioner::Cint
    inner_method::Cint
    inner_max_iterations::Cint
    inner_tolerance::Cdouble
    krylov_dim::Cint
end

function solver_supported(ctx, method, inner)
    rc = ccall(symbol(ctx, :bridge_solver_supported), Cint, (Cint, Cint, Cint),
               method_id(method), !isnothing(inner), isnothing(inner) ? 0 : method_id(inner))
    return !iszero(rc)
end

function create_solver(ctx, gauge, kappa, bc, maxiter, tolerance, opts::SolverOptions)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    rc = ccall(symbol(ctx, :bridge_solver_create_native_ex), Cint,
        (Ref{Ptr{Cvoid}}, Ptr{Cvoid}, Cdouble, Ptr{Cint}, Cint, Cdouble, Ref{SolverOptions}),
        out, gauge, kappa, bc, count_arg(maxiter), tolerance, opts)
    rc == 1 && throw(ArgumentError("invalid or inconsistent Wilson solver settings or gauge on at least one rank. Check bridge_solvers(ctx)"))
    check_status(rc, :bridge_solver_create_native_ex)
    ctx.handles += 1
    return out[]
end

function destroy_solver(ctx, handle)
    rc = ccall(symbol(ctx, :bridge_solver_destroy), Cint, (Ptr{Cvoid},), handle)
    check_status(rc, :bridge_solver_destroy)
    ctx.handles -= 1
end

function set_solver_gauge!(ctx, solver, gauge)
    rc = ccall(symbol(ctx, :bridge_solver_set_gauge_native), Cint,
               (Ptr{Cvoid}, Ptr{Cvoid}), solver, gauge)
    check_status(rc, :bridge_solver_set_gauge_native)
end

function apply_operator!(ctx, solver, dst, src)
    name = dst isa Ptr ? :bridge_apply_native : :bridge_apply
    rc = ccall(symbol(ctx, name), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), solver, dst, src)
    check_status(rc, name)
end

function solve_system!(ctx, solver, dst, src)
    name = dst isa Ptr ? :bridge_solve_native : :bridge_solve
    residual, nconv = Ref{Cdouble}(), Ref{Cint}()
    rc = ccall(symbol(ctx, name), Cint,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ref{Cdouble}, Ref{Cint}),
        solver, dst, src, residual, nconv)
    rc == 3 || check_status(rc, name)
    return (; converged=iszero(rc), residual=residual[], nconv=Int(nconv[]))
end
