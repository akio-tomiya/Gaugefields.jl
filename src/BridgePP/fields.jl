"""Owned C++ field on the active backend. Release with `close` on every rank."""
mutable struct BridgeNativeField{K,C}
    context::C
    handle::Ptr{Cvoid}
end

Base.isopen(field::BridgeNativeField) = field.handle != C_NULL
Base.deepcopy_internal(::BridgeNativeField, ::IdDict) =
    throw(ArgumentError("Bridge++ handles cannot be duplicated by deepcopy"))

"""Borrow the opaque C handle while the native field remains open."""
function bridge_handle(field::BridgeNativeField)
    isopen(field) || throw(ArgumentError("closed Bridge++ field"))
    return field.handle
end

function Base.close(field::BridgeNativeField)
    isopen(field) || return
    ctx = field.context
    destroy_field(ctx, field.handle)
    field.handle = C_NULL
    return nothing
end

function checked_buffer(ctx, field, kind)
    isopen(ctx) || throw(ArgumentError("closed Bridge++ context"))
    field_kind(field) == kind || throw(ArgumentError("different Bridge++ field kinds"))
    a = field_location(field)
    a.NC == 3 && a.PN == ctx.PN && a.PEs == ctx.PEs && a.coords == ctx.coords &&
        a.comm == ctx.comm || throw(DimensionMismatch("incompatible Bridge++ field geometry"))
    return bridge_buffer(field)
end

standard_field(field) = to_bridge(field)

"""Convert a Julia or standard Bridge++ field to an owned field on the selected backend."""
function to_bridge_native(field, ctx::BridgeContext)
    isopen(ctx) || throw(ArgumentError("closed Bridge++ context"))
    standard = standard_field(field)
    kind = field_kind(standard)
    data = checked_buffer(ctx, standard, kind)
    handle = GC.@preserve standard create_field(ctx, kind, data)
    return BridgeNativeField{kind,typeof(ctx)}(ctx, handle)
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
    data = checked_buffer(ctx, field, K)
    GC.@preserve field transfer_field!(ctx, operation, bridge_handle(native), data)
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
