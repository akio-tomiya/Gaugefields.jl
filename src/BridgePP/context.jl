"""
    BridgeContext(library::AbstractString, field; initialize=true)

Open an explicit path to a Bridge++ C wrapper using the geometry of a gauge
configuration or a standard spinor. Relative paths are resolved from pwd().
Pass `initialize=false` to attach to a running instance. Use MPI_COMM_WORLD in
matching order. Close every field and solver before closing the session.
"""
mutable struct BridgeContext{C}
    library_path::String
    library::Ptr{Cvoid}
    PN::NTuple{4,Int}
    PEs::NTuple{4,Int}
    coords::NTuple{4,Int}
    comm::C
    owns_runtime::Bool
    handles::Int

    function BridgeContext(library::AbstractString, field; initialize::Bool=true)
        a = field_location(field)
        a.NC == 3 || throw(DimensionMismatch("the C wrapper requires three colors"))
        dims, grid = Cint[(a.PN .* a.PEs)...], Cint[a.PEs...]
        path, handle = open_library(library, a.comm, initialize)
        ctx = new{typeof(a.comm)}(path, handle, a.PN, a.PEs, a.coords, a.comm, false, 0)
        try
            if initialize
                initialize_runtime(ctx, dims, grid)
                ctx.owns_runtime = true
            end
            pn, origin = local_geometry(ctx)
            mismatch = pn != a.PN || origin != a.PN .* a.coords
            iszero(Communication.allreduce_sum(Int(mismatch), a.comm)) ||
                throw(DimensionMismatch("Bridge++ local geometry differs from the field"))
            return ctx
        catch
            close(ctx)
            rethrow()
        end
    end
end

Base.isopen(ctx::BridgeContext) = ctx.library != C_NULL
Base.deepcopy_internal(::BridgeContext, ::IdDict) =
    throw(ArgumentError("Bridge++ contexts cannot be duplicated by deepcopy"))

function Base.close(ctx::BridgeContext)
    isopen(ctx) || return
    iszero(ctx.handles) || throw(ArgumentError("close native fields and solvers before the context"))
    ctx.owns_runtime && shutdown(ctx)
    Libdl.dlclose(ctx.library)
    ctx.library = C_NULL
    return nothing
end
