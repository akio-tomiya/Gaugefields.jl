field_kind(::AbstractVector{<:Gaugefields_4D_Bridge}) = :gauge
standard_field(U::AbstractVector{<:Gaugefields_4D_Bridge}) = U

function field_location(U::AbstractVector{<:Gaugefields_4D_Bridge})
    bridge_buffer(U)  # Validate the shared buffer and direction order.
    return first(U)
end

# Determine the target layout without allocating a temporary gauge field.
function field_location(U::AbstractVector{<:Gaugefields_4D})
    length(U) == 4 || throw(DimensionMismatch("expected four directions"))
    a = first(U)
    grid, comm = _bridge_layout(a)
    dims = size(a)[3:6]
    all(iszero, dims .% grid) || throw(DimensionMismatch("grid must divide the lattice"))
    coords = Tuple(CartesianIndices(grid)[Communication.comm_rank(comm) + 1]) .- 1
    return (; a.NC, PN=dims .÷ grid, PEs=grid, coords, comm)
end

function to_bridge(native::BridgeNativeField{:gauge})
    ctx = native.context
    data = Array{ComplexF64}(undef, 3, 3, ctx.PN..., 4)
    return copy_bridge!(bridge_gaugefields(data; ctx.PEs, ctx.comm), native)
end
