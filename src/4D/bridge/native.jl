import Libdl
import .AbstractGaugefields_module: to_bridge

export BridgeContext, BridgeNativeField, to_bridge_native, bridge_handle, copy_bridge!

"""
    BridgeContext(library, field; initialize=true)

Open the C wrapper with the standard field's geometry. Pass `initialize=false`
to attach to a running instance. Calls use MPI_COMM_WORLD in matching order.
Close every native field before closing the session.
"""
mutable struct BridgeContext{C}
    library::Ptr{Cvoid}
    PN::NTuple{4,Int}
    PEs::NTuple{4,Int}
    coords::NTuple{4,Int}
    comm::C
    owns_runtime::Bool
    fields::Int
end

"""Owned C++ field on the active backend. Release with `close` on every rank."""
mutable struct BridgeNativeField{K,C}
    context::C
    handle::Ptr{Cvoid}
end

Base.isopen(ctx::BridgeContext) = ctx.library != C_NULL
Base.isopen(field::BridgeNativeField) = field.handle != C_NULL
Base.deepcopy_internal(::Union{BridgeContext,BridgeNativeField}, ::IdDict) =
    throw(ArgumentError("Bridge++ handles cannot be duplicated by deepcopy"))

function _bridge_symbol(ctx, name)
    isopen(ctx) || throw(ArgumentError("closed Bridge++ context"))
    return Libdl.dlsym(ctx.library, name)
end

function _bridge_status(rc, operation)
    iszero(rc) || error("Bridge++ $operation failed with status $rc")
    return nothing
end

_bridge_location(U::AbstractVector{<:Gaugefields_4D_Bridge}) = first(U)
_bridge_kind(::AbstractVector{<:Gaugefields_4D_Bridge}) = :gauge

function BridgeContext(library::AbstractString, field; initialize=true)
    bridge_buffer(field)
    a = _bridge_location(field)
    a.NC == 3 || throw(DimensionMismatch("the C wrapper requires three colors"))
    dims = Cint[(a.PN .* a.PEs)...]
    grid = Cint[a.PEs...]
    # MPI and accelerator runtimes may retain callbacks until process exit.
    # Balance dlopen with dlclose but keep the code mapped for those callbacks.
    flags = Libdl.RTLD_LAZY | Libdl.RTLD_LOCAL | Libdl.RTLD_NODELETE
    ctx = BridgeContext(Libdl.dlopen(library, flags), a.PN, a.PEs, a.coords, a.comm, false, 0)
    try
        for sym in (:bridge_field_create, :bridge_field_destroy, :bridge_field_write,
                    :bridge_field_read, :bridge_local_geometry, :bridge_shutdown)
            _bridge_symbol(ctx, sym)
        end
        if initialize
            rc = ccall(_bridge_symbol(ctx, :bridge_init), Cint,
                       (Ptr{Cint}, Ptr{Cint}), dims, grid)
            # The wrapper can start MPI before reporting invalid geometry.
            if rc == 1 || rc == 4
                ccall(_bridge_symbol(ctx, :bridge_shutdown), Cint, ())
            end
            _bridge_status(rc, :bridge_init)
            ctx.owns_runtime = true
        end
        pn, origin = similar(dims), similar(dims)
        rc = ccall(_bridge_symbol(ctx, :bridge_local_geometry), Cint,
                   (Ptr{Cint}, Ptr{Cint}), pn, origin)
        _bridge_status(rc, :bridge_local_geometry)
        mismatch = Tuple(pn) != a.PN || Tuple(origin) != a.PN .* a.coords
        iszero(Communication.allreduce_sum(Int(mismatch), a.comm)) ||
            throw(DimensionMismatch("Bridge++ local geometry differs from the field"))
        return ctx
    catch
        close(ctx)
        rethrow()
    end
end

function Base.close(ctx::BridgeContext)
    isopen(ctx) || return
    iszero(ctx.fields) || throw(ArgumentError("close native fields before the context"))
    if ctx.owns_runtime
        rc = ccall(_bridge_symbol(ctx, :bridge_shutdown), Cint, ())
        _bridge_status(rc, :bridge_shutdown)
    end
    Libdl.dlclose(ctx.library)
    ctx.library = C_NULL
    return nothing
end

"""Borrow the opaque C handle while the native field remains open."""
function bridge_handle(field::BridgeNativeField)
    isopen(field) || throw(ArgumentError("closed Bridge++ field"))
    return field.handle
end

function Base.close(field::BridgeNativeField)
    isopen(field) || return
    ctx = field.context
    rc = ccall(_bridge_symbol(ctx, :bridge_field_destroy), Cint, (Ptr{Cvoid},), field.handle)
    _bridge_status(rc, :bridge_field_destroy)
    field.handle = C_NULL
    ctx.fields -= 1
    return nothing
end

function _checked_buffer(ctx, field, kind)
    isopen(ctx) || throw(ArgumentError("closed Bridge++ context"))
    _bridge_kind(field) == kind || throw(ArgumentError("different Bridge++ field kinds"))
    a = _bridge_location(field)
    a.NC == 3 && a.PN == ctx.PN && a.PEs == ctx.PEs && a.coords == ctx.coords &&
        a.comm == ctx.comm || throw(DimensionMismatch("incompatible Bridge++ field geometry"))
    return bridge_buffer(field)
end

"""Convert standard storage to a new native C++ field on the selected CPU or GPU backend."""
function to_bridge_native(field, ctx::BridgeContext)
    kind = _bridge_kind(field)
    data = _checked_buffer(ctx, field, kind)
    out = Ref{Ptr{Cvoid}}(C_NULL)
    rc = GC.@preserve field ccall(_bridge_symbol(ctx, :bridge_field_create), Cint,
        (Ref{Ptr{Cvoid}}, Cint, Ptr{ComplexF64}, Csize_t),
        out, kind == :gauge ? 1 : 2, data, sizeof(data))
    _bridge_status(rc, :bridge_field_create)
    ctx.fields += 1
    return BridgeNativeField{kind,typeof(ctx)}(ctx, out[])
end

function to_bridge_native(f::Function, field, ctx::BridgeContext)
    native = to_bridge_native(field, ctx)
    try
        return f(native)
    finally
        close(native)
    end
end

function _copy_bridge!(native::BridgeNativeField{K}, field, operation) where {K}
    ctx = native.context
    data = _checked_buffer(ctx, field, K)
    rc = GC.@preserve field ccall(_bridge_symbol(ctx, operation), Cint,
        (Ptr{Cvoid}, Ptr{ComplexF64}, Csize_t), bridge_handle(native), data, sizeof(data))
    _bridge_status(rc, operation)
end

"""Copy between preallocated standard and native storage in either direction."""
function copy_bridge!(dst::BridgeNativeField, src)
    _copy_bridge!(dst, src, :bridge_field_write)
    return dst
end
function copy_bridge!(dst, src::BridgeNativeField)
    _copy_bridge!(src, dst, :bridge_field_read)
    return dst
end
copy_bridge!(::BridgeNativeField, ::BridgeNativeField) =
    throw(ArgumentError("one field must use standard host storage"))

function to_bridge(native::BridgeNativeField{:gauge})
    ctx = native.context
    data = Array{ComplexF64}(undef, 3, 3, ctx.PN..., 4)
    return copy_bridge!(bridge_gaugefields(data; ctx.PEs, ctx.comm), native)
end
