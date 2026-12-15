module GaugefieldsMPIExt

using Gaugefields
using MPI

import Gaugefields.Communication:
    allreduce_sum,
    barrier,
    broadcast,
    broadcast!,
    communicator_ready,
    comm_rank,
    comm_size,
    prepare_communicator

default_communicator() = MPI.COMM_WORLD

@inline communicator_ready(::MPI.Comm) = MPI.Initialized() && !MPI.Finalized()

@inline function prepare_communicator(comm::MPI.Comm)
    MPI.Finalized() && throw(ArgumentError(
        "MPI has already been finalized; restart Julia before constructing " *
        "an MPI gauge field"))
    MPI.Initialized() || MPI.Init()
    return comm
end

@inline comm_size(comm::MPI.Comm) = MPI.Comm_size(comm)
@inline comm_rank(comm::MPI.Comm) = MPI.Comm_rank(comm)
@inline barrier(comm::MPI.Comm) = MPI.Barrier(comm)
@inline broadcast(value, root::Integer, comm::MPI.Comm) =
    MPI.bcast(value, root, comm)
@inline broadcast!(value, root::Integer, comm::MPI.Comm) =
    MPI.Bcast!(value, root, comm)
@inline allreduce_sum(value, comm::MPI.Comm) = MPI.Allreduce(value, MPI.SUM, comm)

# LatticeMatrices uses MPI Cartesian ranks. Bridge++ defaults to x-fastest
# process coordinates. Exchange one local block with the corresponding peers.
function Gaugefields.AbstractGaugefields_module._bridge_exchange!(out, input, lattice, coords, pack)
    cart_rank = MPI.Cart_rank(lattice.cart, collect(coords))
    bridge_rank = LinearIndices(lattice.dims)[(lattice.coords .+ 1)...] - 1
    dest, source = pack ? (bridge_rank, cart_rank) : (cart_rank, bridge_rank)
    MPI.Sendrecv!(input, out, lattice.cart; dest, source, sendtag=0, recvtag=0)
    return nothing
end

end
