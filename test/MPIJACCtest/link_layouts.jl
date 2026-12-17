# Run on two ranks with the JACC threads backend, or with one GPU per rank.
using MPI
MPI.Initialized() || MPI.Init()
import JACC
JACC.@init_backend
using Gaugefields, Test
import LatticeMatrices as LM

function check_distributed_layouts()
    comm = MPI.COMM_WORLD
    @assert MPI.Comm_size(comm) == 2
    dims = (4, 4, 4, 8)
    args = (; process_grid=(1,1,1,2), comm, boundary=(1,1,1,-1))
    ref = gauge_configuration(dims; args..., start=:hot, seed=555)
    links = LM.gather_and_bcast_matrix.(getproperty.(ref,:U))
    plaq = measure_plaquette(ref)
    polyakov = measure_polyakov_loop(ref)
    @testset "Distributed gauge links" begin
        for layout in (LM.SiteFirstLayout(), LM.BlockedLayout{32}(),
                       LM.EvenOddLayout(LM.SplitComplexLayout{32}()))
            U = gauge_configuration(dims; args..., layout)
            copy_configuration!(U, ref)
            @test LM.gather_and_bcast_matrix.(getproperty.(U,:U)) == links
            @test measure_plaquette(U) ≈ plaq
            @test measure_polyakov_loop(U) ≈ polyakov
            @test typeof(copy_configuration(U)) == typeof(U)
            moved = shift_U(U[1], 4)
            try
                offset = U[1].U.coords[4] * 4
                expected = offset == 0 ? links[1][1,1,1,1,1,5] : -links[1][1,1,1,1,1,1]
                @test moved[1,1,1,1,1,4] == expected
            finally
                close(moved)
            end
        end
    end
end
check_distributed_layouts()
