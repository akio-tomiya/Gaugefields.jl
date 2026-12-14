# Exercise process shutdown when the wrapper itself initializes MPI.
using Gaugefields, LatticeDiracOperators, Test

@testset "Standalone C wrapper lifetime" begin
    g = gauge_configuration((4, 4, 4, 8); backend=BridgeBackend(), start=:hot, seed=1)
    x = Initialize_pseudofermion_fields(g[1], "Wilson")
    ctx = BridgeContext(abspath(only(ARGS)), x)
    try
        s = to_bridge_native(g, ctx) do n
            @test bridge_buffer(to_bridge(n)) == bridge_buffer(g)
            copy_bridge!(n, g)
            @test_throws ArgumentError deepcopy(n)
            BridgeSolver(n; kappa=0.07, solver=:CGNR)
        end
        try
            @test_throws ArgumentError close(ctx)
            @test solve!(x, s, x) == (converged=true, residual=0.0, nconv=0)
        finally
            close(s)
        end
        to_bridge_native(x, ctx) do n
            @test bridge_buffer(to_bridge(n)) == bridge_buffer(x)
        end
    finally
        close(ctx)
    end
    @test !isopen(ctx)
end
