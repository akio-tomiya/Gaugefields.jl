module BridgeGaugefieldsTests

import JACC
JACC.@init_backend
using Gaugefields
import LatticeMatrices
using LinearAlgebra: tr
using Test

const GF = Gaugefields.AbstractGaugefields_module
const C = Gaugefields.Communication

@testset "Bridge++ standard gauge fields" begin
    comm = C.prepare_communicator(C.default_communicator())
    n = C.comm_size(comm)
    rank = C.comm_rank(comm)
    grid = n == 4 ? (2, 2, 1, 1) : (1, 1, 1, n)
    dims = (4, 4, 4, 8)
    pn = dims .÷ grid
    ranges(coords) = ntuple(d -> (coords[d] * pn[d] + 1):((coords[d] + 1) * pn[d]), 4)
    coords = Tuple(CartesianIndices(grid)[rank + 1]) .- 1
    indices = 1:(9 * prod(dims) * 4)
    # Every real and imaginary component, site, direction and color is distinguishable.
    reference = reshape(ComplexF64.(indices, .-indices), 3, 3, dims..., 4)
    raw = reference[:, :, ranges(coords)..., :]
    B = bridge_gaugefields(raw; PEs=grid, comm)
    @test bridge_buffer(B) === raw
    @testset "Explicit Bridge++ library" begin
        @test parentmodule(BridgeContext) === Gaugefields.BridgePP
        @test !applicable(BridgeContext, B)
        @test_throws ArgumentError BridgeContext("", B)
        @test_throws ArgumentError BridgeContext("  ", B; initialize=false)
        @test_throws ArgumentError BridgeContext(joinpath(@__DIR__, "missing-wrapper.so"), B)
        @test_throws ArgumentError BridgeContext(@__DIR__, B)
    end
    @test gauge_backend(B) isa BridgeBackend
    @test gauge_process_grid(B) == grid
    @test gauge_lattice_size(B) == dims
    @test gauge_halo_width(B) == 0
    @test B[3][1, 2, 2, 1, 1, 1] == raw[2, 1, 2, 1, 1, 1, 3]
    @test B[3][1, 2, 2] == raw[2, 1, 2, 1, 1, 1, 3]
    @test B[3][:, :, 2] == transpose(raw[:, :, 2, 1, 1, 1, 3])
    dup = copy_configuration(B)
    dup[1][:, :, 1] = B[3][:, :, 2]
    @test bridge_buffer(dup)[:, :, 1, 1, 1, 1, 1] == raw[:, :, 2, 1, 1, 1, 3]
    dup[2][3, 1, 1] = 7 - 9im
    @test bridge_buffer(dup)[1, 3, 1, 1, 1, 1, 2] == 7 - 9im
    @test B[2][3, 1, 1] != dup[2][3, 1, 1]
    @test_throws ArgumentError bridge_buffer(reverse(B))
    @test_throws DimensionMismatch to_bridge(B[1:3])
    @test_throws DimensionMismatch bridge_gaugefields(raw[:, :, :, :, :, :, 1:3])
    @test_throws ArgumentError gauge_configuration(dims; backend=BridgeBackend(), halo=1)
    cold = gauge_configuration(dims; backend=BridgeBackend(), process_grid=grid, comm)
    @test_throws ArgumentError gauge_configuration(dims; backend=BridgeBackend(), eltype=ComplexF32)
    @test_throws DimensionMismatch from_bridge(B, cold[1:3])
    @test tr(cold[1]) == 3 * prod(dims)
    @test bridge_buffer(to_bridge(from_bridge(B))) == raw

    @testset "LatticeMatrices $T" for T in (ComplexF64, ComplexF32)
        prototype = gauge_configuration(dims; process_grid=grid, comm, halo=1, eltype=T)
        fields = from_bridge(B, prototype)
        @test typeof(fields) == typeof(prototype)
        @test gauge_halo_width(fields) == 1
        for μ in 1:4
            lattice = fields[μ].U
            @test !LatticeMatrices.halo_is_dirty(lattice)
            expected = reference[:, :, ranges(lattice.coords)..., μ]
            core = Array(lattice.A)[:, :, 2:end-1, 2:end-1, 2:end-1, 2:end-1]
            @test core == permutedims(expected, (2, 1, 3, 4, 5, 6))
        end
        @test bridge_buffer(to_bridge(fields)) == raw
        @test copy_configuration!(prototype, B) === prototype
        @test copy_configuration!(dup, prototype) === dup
        @test bridge_buffer(dup) == raw
    end

    @testset "Real storage $T" for T in (Float32, Float64)
        prototype = gauge_configuration(dims; process_grid=grid, comm, eltype=T)
        real_links = bridge_gaugefields(complex.(real.(raw)); PEs=grid, comm)
        @test bridge_buffer(to_bridge(from_bridge(real_links, prototype))) == real.(raw)
        @test_throws ArgumentError from_bridge(B, prototype)
    end

    if n == 1
        @test measure_plaquette(cold) ≈ 1
        @test measure_polyakov_loop(cold) ≈ 1
        hot = gauge_configuration(dims; backend=BridgeBackend(), start=:hot, seed=17)
        @test bridge_buffer(hot) == bridge_buffer(to_bridge(
            gauge_configuration(dims; start=:hot, seed=17)))
        owner = Ref(raw)
        borrowed = unsafe_wrap(Array, pointer(raw), size(raw); own=false)
        shared = bridge_gaugefields(borrowed; owner)
        @test shared[1].owner === owner
        @test pointer(bridge_buffer(shared)) == pointer(raw)
        @test bridge_buffer(to_bridge(from_bridge(shared))) == raw
        serial = from_bridge(B)
        @test serial[3][2, 3, 1, 2, 3, 4] == B[3][2, 3, 1, 2, 3, 4]
        wing = [GF.Gaugefields_4D_wing(3, 1, dims...) for _ in 1:4]
        copy_configuration!(wing, B)
        @test wing[1].U[:, :, 1, 2, 2, 2] == wing[1].U[:, :, end-1, 2, 2, 2]
        @test bridge_buffer(to_bridge(from_bridge(B, wing))) == raw
        for accelerator in ("JACC", "threads")
            acc = [GF.Gaugefields_4D_accelerator(3, dims..., (2, 2, 2, 2);
                accelerator) for _ in 1:4]
            @test bridge_buffer(to_bridge(from_bridge(B, acc))) == raw
        end
    else
        for constructor in (
            () -> GF.identityGaugefields_4D_nowing_mpi(3, dims..., grid; verbose_level=0),
            () -> GF.identityGaugefields_4D_wing_mpi(3, dims..., 1, grid; verbose_level=0),
        )
            legacy = [constructor() for _ in 1:4]
            @test bridge_buffer(to_bridge(from_bridge(B, legacy))) == raw
        end
    end
end

end
