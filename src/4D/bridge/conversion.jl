_bridge_layout(a::Gaugefields_4D_MPILattice) = (a.U.dims, a.U.comm)
_bridge_layout(a::Gaugefields_4D_Bridge) = (a.PEs, a.comm)
_bridge_layout(a::Gaugefields_4D_nowing_mpi) = (a.PEs, a.comm)
_bridge_layout(::Gaugefields_4D) = ((1, 1, 1, 1), SerialCommunicator())

function _check_bridge_copy(a, b)
    size(a) == size(b) || throw(DimensionMismatch("color counts or lattice extents differ"))
    grid, comm = _bridge_layout(a)
    other_grid, other_comm = _bridge_layout(b)
    grid == other_grid || throw(DimensionMismatch("process grids differ"))
    prod(grid) == 1 || comm == other_comm || throw(ArgumentError("communicators differ"))
end

"""Copy a 4D configuration to a new rank-local Bridge++ standard buffer."""
function to_bridge(U::Vector{<:Gaugefields_4D})
    length(U) == 4 || throw(DimensionMismatch("expected four directions"))
    a = first(U)
    grid, comm = _bridge_layout(a)
    result = _new_bridge(a.NC, size(a)[3:6], grid, comm, a.verbose_print.level)
    substitute_U!(result, U)
    return result
end

"""
    from_bridge(U[, prototype])

Copy into independent fields with the storage type and halo of `prototype`.
Defaults to serial nowing storage on one rank and LatticeMatrices on multiple ranks.
"""
function from_bridge(U::Vector{<:Gaugefields_4D_Bridge}, prototype::Vector{<:Gaugefields_4D})
    length(U) == length(prototype) == 4 || throw(DimensionMismatch("expected four directions"))
    result = similar(prototype)
    substitute_U!(result, U)
    return result
end

function from_bridge(U::Vector{<:Gaugefields_4D_Bridge})
    length(U) == 4 || throw(DimensionMismatch("expected four directions"))
    a = first(U)
    distributed = get_nprocs(a) > 1
    result = Initialize_Gaugefields(a.NC, Int(distributed), size(a)[3:6]...;
        isMPILattice=distributed, PEs=a.PEs, comm=a.comm, verbose_level=a.verbose_print.level)
    substitute_U!(result, U)
    return result
end

function _copy_bridge_links!(a, b)
    length(a) == length(b) == 4 || throw(DimensionMismatch("expected four directions"))
    for μ in 1:4
        substitute_U!(a[μ], b[μ])
    end
    return nothing
end

substitute_U!(a::Vector{<:Gaugefields_4D_Bridge}, b::Vector{<:Gaugefields_4D}) =
    _copy_bridge_links!(a, b)
substitute_U!(a::Vector{<:Gaugefields_4D}, b::Vector{<:Gaugefields_4D_Bridge}) =
    _copy_bridge_links!(a, b)
substitute_U!(a::Vector{<:Gaugefields_4D_Bridge}, b::Vector{<:Gaugefields_4D_Bridge}) =
    _copy_bridge_links!(a, b)

function substitute_U!(a::Gaugefields_4D_Bridge, b::Gaugefields_4D_Bridge)
    _check_bridge_copy(a, b)
    GC.@preserve a b copyto!(a.U, b.U)
    return nothing
end

function _bridge_interior(a, pn)
    ranges = ntuple(d -> (a.NDW + 1):(a.NDW + pn[d]), 4)
    return view(a.U, :, :, ranges...)
end

function _pack_bridge!(a, b)
    _check_bridge_copy(a, b)
    GC.@preserve a permutedims!(a.U, _bridge_interior(b, a.PN), _bridge_permutation)
    return nothing
end

function _unpack_bridge!(a, b)
    _check_bridge_copy(a, b)
    GC.@preserve b permutedims!(_bridge_interior(a, b.PN), b.U, _bridge_permutation)
    set_wing_U!(a)
    return nothing
end

for Link in (Gaugefields_4D_nowing, Gaugefields_4D_wing, Gaugefields_4D_nowing_mpi)
    @eval begin
        substitute_U!(a::Gaugefields_4D_Bridge, b::$Link) = _pack_bridge!(a, b)
        substitute_U!(a::$Link, b::Gaugefields_4D_Bridge) = _unpack_bridge!(a, b)
    end
end

# Legacy accelerators store either flat JACC sites or pairs of block indices.
function _bridge_accelerator!(bridge, acc, pack)
    _check_bridge_copy(bridge, acc)
    buf = pack ? Array(acc.U) : Array{eltype(acc.U)}(undef, size(acc.U))
    for r in 1:size(buf, 4), b in 1:size(buf, 3)
        pos = ndims(buf) == 3 ? Tuple(CartesianIndices(bridge.PN)[b]) :
            fourdim_cordinate(b, r, acc.blockinfo)
        for j in 1:acc.NC, i in 1:acc.NC
            if pack
                bridge[i, j, pos...] = buf[i, j, b, r]
            else
                buf[i, j, b, r] = bridge[i, j, pos...]
            end
        end
    end
    pack || copyto!(acc.U, buf)
    return nothing
end
substitute_U!(a::Gaugefields_4D_Bridge, b::Gaugefields_4D_accelerator) =
    _bridge_accelerator!(a, b, true)
substitute_U!(a::Gaugefields_4D_accelerator, b::Gaugefields_4D_Bridge) =
    _bridge_accelerator!(b, a, false)

# Only the local interior crosses the device boundary. The packed array
# contains one direction, with the column varying fastest.
@inline function _bridge_site!(site, packed, field, indexer, nw, nc, pack)
    x, y, z, t = delinearize(indexer, site, nw)
    @inbounds for i in 1:nc, j in 1:nc
        k = j + nc * ((i - 1) + nc * (site - 1))
        if pack
            packed[k] = field[i, j, x, y, z, t]
        else
            field[i, j, x, y, z, t] = eltype(field) <: Real ? real(packed[k]) : packed[k]
        end
    end
    return nothing
end

function _bridge_exchange! end

function _bridge_lattice!(bridge, link, pack)
    _check_bridge_copy(bridge, link)
    lattice = link.U
    if !pack && eltype(lattice.A) <: Real
        # All ranks must agree before any peer starts an exchange or a halo update.
        has_imaginary = GC.@preserve bridge !all(isreal, bridge.U)
        iszero(allreduce_sum(Int(has_imaginary), bridge.comm)) ||
            throw(ArgumentError("complex links with nonzero imaginary parts require complex storage"))
    end
    reorder = bridge.coords != lattice.coords
    host = reorder ? similar(bridge.U) : bridge.U
    GC.@preserve bridge begin
        if reorder && !pack
            _bridge_exchange!(host, bridge.U, lattice, bridge.coords, false)
        end
        if lattice.A isa Array
            ranges = ntuple(d -> (lattice.nw + 1):(lattice.nw + lattice.PN[d]), 4)
            core = view(lattice.A, :, :, ranges...)
            dst, src = pack ? (host, core) : (core, host)
            permutedims!(dst, src, _bridge_permutation)
        else
            device = similar(layout_storage(lattice), ComplexF64, length(host))
            # Transfer directly to/from a dense Array even for a direction view.
            buffer = reorder ? host : parent(bridge.U)
            offset = reorder ? 1 : 1 + (bridge.μ - 1) * length(host)
            pack || copyto!(device, 1, buffer, offset, length(host))
            JACC.parallel_for(prod(lattice.PN), _bridge_site!, device, lattice.A,
                              lattice.indexer, lattice.nw, link.NC, pack)
            JACC.synchronize()
            pack && copyto!(buffer, offset, device, 1, length(host))
        end
        if reorder && pack
            _bridge_exchange!(bridge.U, host, lattice, bridge.coords, true)
        end
    end
    if !pack
        mark_lattice_dirty!(lattice)
        set_wing_U!(link)
    end
    return nothing
end
substitute_U!(a::Gaugefields_4D_Bridge, b::Gaugefields_4D_MPILattice) =
    _bridge_lattice!(a, b, true)
substitute_U!(a::Gaugefields_4D_MPILattice, b::Gaugefields_4D_Bridge) =
    _bridge_lattice!(b, a, false)
