import ..Communication: SerialCommunicator, allreduce_sum

"""
    Gaugefields_4D_Bridge

One direction in a Bridge++ standard Field_G host buffer. Logical indices
are (row, column, x, y, z, t). The two color indices are reversed in storage.
Coordinates are rank-local and one-based, with no halo. Use `to_bridge` to
convert a configuration or `bridge_gaugefields` to share existing memory.
"""
struct Gaugefields_4D_Bridge{NC,A,O,C} <: Gaugefields_4D{NC}
    U::A
    owner::O
    μ::Int
    NC::Int
    NX::Int
    NY::Int
    NZ::Int
    NT::Int
    NV::Int
    NDW::Int
    mpi::Bool
    PEs::NTuple{4,Int}
    PN::NTuple{4,Int}
    coords::NTuple{4,Int}
    comm::C
    verbose_print::Verbose_print
end

function _bridge_grid(PEs, comm)
    grid = isnothing(PEs) ? (1, 1, 1, comm_size(comm)) : Tuple(Int.(PEs))
    length(grid) == 4 && all(>(0), grid) && prod(grid) == comm_size(comm) ||
        throw(ArgumentError("expected four positive process counts matching the communicator"))
    return grid
end

function _bridge_link(data, owner, μ, grid, comm, verbose_level)
    nc = size(data, 1)
    pn = size(data)[3:6]
    global_size = pn .* grid
    rank = comm_rank(comm)
    # The default Bridge++ grid map is xyzt, with x varying fastest.
    coords = Tuple(CartesianIndices(grid)[rank + 1]) .- 1
    link = selectdim(data, 7, μ)
    return Gaugefields_4D_Bridge{nc,typeof(link),typeof(owner),typeof(comm)}(
        link, owner, μ, nc, global_size..., prod(global_size), 0, comm_size(comm) > 1,
        grid, pn, coords, comm, Verbose_print(verbose_level; myid=rank))
end

"""
    bridge_gaugefields(data::Array{ComplexF64,7}; owner=data, PEs=nothing, comm=nothing)

Wrap four directions without copying or initializing their contents.
`data` has shape (NC, NC, local_x, local_y, local_z, local_t, 4) in
Bridge++ standard order. For an array borrowed from C++ using
`unsafe_wrap(...; own=false)`, supply the owning object as `owner`.
Keep it open and never resize the underlying field while any view is live.
"""
function bridge_gaugefields(data::Array{ComplexF64,7};
                           owner=data, PEs=nothing, comm=nothing, verbose_level=0)
    size(data, 1) == size(data, 2) && size(data, 7) == 4 && !isempty(data) ||
        throw(DimensionMismatch("expected nonempty square color matrices and four directions"))
    communicator = prepare_communicator(resolve_communicator(comm))
    grid = _bridge_grid(PEs, communicator)
    return [_bridge_link(data, owner, μ, grid, communicator, verbose_level) for μ in 1:4]
end

"""Return the shared, rank-local Field_G array. Preserve the links during foreign calls."""
function bridge_buffer(U::AbstractVector{<:Gaugefields_4D_Bridge})
    length(U) == 4 || throw(DimensionMismatch("expected four directions"))
    data = parent(first(U).U)
    all(μ -> parent(U[μ].U) === data && U[μ].μ == μ, 1:4) ||
        throw(ArgumentError("links must be in direction order and share one buffer"))
    return data
end

function _new_bridge(nc, dims, grid, comm, verbose_level)
    length(dims) == 4 && nc > 0 && all(>(0), dims) ||
        throw(ArgumentError("Bridge++ requires four positive extents and a positive color count"))
    all(iszero, dims .% grid) || throw(DimensionMismatch("grid must divide the lattice"))
    data = Array{ComplexF64}(undef, nc, nc, (dims .÷ grid)..., 4)
    return bridge_gaugefields(data; PEs=grid, comm, verbose_level)
end

function _initialize_bridge(nc, ndw, dims; condition, PEs, comm, verbose_level,
                            singleprecision, elementtype, randomnumber, seed, rng_algorithm)
    ndw == 0 || throw(ArgumentError("Bridge++ standard storage requires NDW=0"))
    !singleprecision && elementtype in (nothing, ComplexF64) ||
        throw(ArgumentError("Bridge++ standard storage requires ComplexF64"))
    communicator = prepare_communicator(resolve_communicator(comm))
    grid = _bridge_grid(PEs, communicator)
    U = _new_bridge(nc, dims, grid, communicator, verbose_level)
    if condition == "cold"
        unit_U!(U)
    elseif condition == "hot"
        for μ in 1:4
            link = randomGaugefields_4D_MPILattice(nc, dims...; NDW=0, PEs=grid,
                comm=communicator, verbose_level, randomnumber, seed, rng_algorithm, direction=μ)
            substitute_U!(U[μ], link)
        end
    else
        throw(ArgumentError("expected a cold or hot start"))
    end
    return U
end

Base.eltype(::Type{<:Gaugefields_4D_Bridge}) = ComplexF64
Base.eltype(::Gaugefields_4D_Bridge) = ComplexF64
get_myrank(x::Gaugefields_4D_Bridge) = comm_rank(x.comm)
get_nprocs(x::Gaugefields_4D_Bridge) = comm_size(x.comm)
get_myrank(U::Vector{<:Gaugefields_4D_Bridge}) = get_myrank(first(U))
get_nprocs(U::Vector{<:Gaugefields_4D_Bridge}) = get_nprocs(first(U))
barrier(x::Gaugefields_4D_Bridge) = barrier(x.comm)
set_wing_U!(::Gaugefields_4D_Bridge) = nothing

# A logical view also preserves row/column order for matrix slices such as link[:, :, site].
const _bridge_permutation = (2, 1, 3, 4, 5, 6)
@inline _logical_links(a::Gaugefields_4D_Bridge) = PermutedDimsArray(a.U, _bridge_permutation)

Base.@propagate_inbounds function Base.getindex(a::Gaugefields_4D_Bridge, i, j, x, y, z, t)
    GC.@preserve a _logical_links(a)[i, j, x, y, z, t]
end
Base.@propagate_inbounds function Base.setindex!(a::Gaugefields_4D_Bridge, v, i, j, x, y, z, t)
    GC.@preserve a _logical_links(a)[i, j, x, y, z, t] = v
    return v
end
Base.@propagate_inbounds Base.getindex(a::Gaugefields_4D_Bridge, i, j, site::Integer) =
    a[i, j, Tuple(CartesianIndices(a.PN)[site])...]
Base.@propagate_inbounds Base.setindex!(a::Gaugefields_4D_Bridge, v, i, j, site::Integer) =
    setindex!(a, v, i, j, Tuple(CartesianIndices(a.PN)[site])...)
setvalue!(a::Gaugefields_4D_Bridge, v, i, j, x, y, z, t) = setindex!(a, v, i, j, x, y, z, t)

function Base.similar(a::Gaugefields_4D_Bridge)
    data = Array{ComplexF64}(undef, a.NC, a.NC, a.PN..., 1)
    return _bridge_link(data, data, 1, a.PEs, a.comm, a.verbose_print.level)
end
function Base.similar(U::Vector{<:Gaugefields_4D_Bridge})
    a = first(U)
    return _new_bridge(a.NC, size(a)[3:6], a.PEs, a.comm, a.verbose_print.level)
end
function clear_U!(a::Gaugefields_4D_Bridge)
    GC.@preserve a fill!(a.U, 0)
    return nothing
end
function unit_U!(a::Gaugefields_4D_Bridge)
    clear_U!(a)
    for s in 1:prod(a.PN), i in 1:a.NC
        @inbounds a[i, i, s] = 1
    end
    return nothing
end
function LinearAlgebra.tr(a::Gaugefields_4D_Bridge)
    value = sum(a[i, i, s] for i in 1:a.NC, s in 1:prod(a.PN))
    return allreduce_sum(value, a.comm)
end

include("conversion.jl")
