"""Owned C++ gauge field on the active backend. Release with `close` on every rank."""
mutable struct BridgeNativeGaugefield{C}
    context::C
    handle::Ptr{Cvoid}
end

Base.isopen(field::BridgeNativeGaugefield) = field.handle != C_NULL
Base.deepcopy_internal(::BridgeNativeGaugefield, ::IdDict) =
    throw(ArgumentError("Bridge++ handles cannot be duplicated by deepcopy"))

"""Borrow the opaque C handle while the native field remains open."""
function bridge_handle(field::BridgeNativeGaugefield)
    isopen(field) || throw(ArgumentError("closed Bridge++ field"))
    return field.handle
end

function Base.close(field::BridgeNativeGaugefield)
    isopen(field) || return
    ctx = field.context
    destroy_gauge(ctx, field.handle)
    field.handle = C_NULL
    return nothing
end

function checked_buffer(ctx, field)
    isopen(ctx) || throw(ArgumentError("closed Bridge++ context"))
    a = field_location(field)
    a.NC == 3 && a.PN == ctx.PN && a.PEs == ctx.PEs && a.coords == ctx.coords &&
        a.comm == ctx.comm || throw(DimensionMismatch("incompatible Bridge++ field geometry"))
    return bridge_buffer(field)
end

standard_field(field) = to_bridge(field)

"""Convert a Julia or standard Bridge++ field to an owned field on the selected backend."""
function to_bridge_native(field::AbstractVector{<:Gaugefields_4D}, ctx::BridgeContext)
    isopen(ctx) || throw(ArgumentError("closed Bridge++ context"))
    standard = standard_field(field)
    data = checked_buffer(ctx, standard)
    handle = GC.@preserve standard create_gauge(ctx, data)
    return BridgeNativeGaugefield(ctx, handle)
end

function to_bridge_native(f::Function, field, ctx::BridgeContext)
    native = to_bridge_native(field, ctx)
    try
        return f(native)
    finally
        close(native)
    end
end

function _copy_bridge!(native::BridgeNativeGaugefield, field::AbstractVector{<:Gaugefields_4D_Bridge}, operation)
    ctx = native.context
    data = checked_buffer(ctx, field)
    GC.@preserve field transfer_field!(ctx, operation, bridge_handle(native), data)
end

"""Copy between standard and native gauge storage in either direction."""
function copy_bridge!(dst::BridgeNativeGaugefield, src::AbstractVector{<:Gaugefields_4D_Bridge})
    _copy_bridge!(dst, src, :bridge_gauge_write)
    return dst
end
function copy_bridge!(dst::AbstractVector{<:Gaugefields_4D_Bridge}, src::BridgeNativeGaugefield)
    _copy_bridge!(src, dst, :bridge_gauge_read)
    return dst
end
