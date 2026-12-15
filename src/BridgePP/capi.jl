# Keep in sync with BRIDGE_ABI_VERSION in optional/bridgepp-c/include/bridge_c.h.
const ABI_VERSION = 2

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
        for name in (:bridge_gauge_create, :bridge_gauge_destroy, :bridge_gauge_write,
                     :bridge_gauge_read, :bridge_local_geometry, :bridge_shutdown)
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

# Check an optional extension on every rank before entering its collective calls.
function require_api(ctx, query, version, label)
    isopen(ctx) || throw(ArgumentError("closed Bridge++ context"))
    ptr = Libdl.dlsym(ctx.library, query; throw_error=false)
    valid = !isnothing(ptr) && ccall(ptr, Cint, ()) == version
    iszero(Communication.allreduce_sum(Int(!valid), ctx.comm)) ||
        throw(ArgumentError("every rank needs $label ABI $version. Check the library passed to BridgeContext"))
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

function create_gauge(ctx, data)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    rc = ccall(symbol(ctx, :bridge_gauge_create), Cint,
        (Ref{Ptr{Cvoid}}, Ptr{ComplexF64}, Csize_t),
        out, data, sizeof(data))
    check_status(rc, :bridge_gauge_create)
    ctx.handles += 1
    return out[]
end

function transfer_field!(ctx, operation, handle, data)
    rc = ccall(symbol(ctx, operation), Cint, (Ptr{Cvoid}, Ptr{ComplexF64}, Csize_t),
               handle, data, sizeof(data))
    check_status(rc, operation)
end

function destroy_gauge(ctx, handle)
    rc = ccall(symbol(ctx, :bridge_gauge_destroy), Cint, (Ptr{Cvoid},), handle)
    check_status(rc, :bridge_gauge_destroy)
    ctx.handles -= 1
end
