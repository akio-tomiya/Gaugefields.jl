# A standalone check requiring only Gaugefields and the Julia standard library.
using Gaugefields, Libdl, Test

@testset "Bridge++ gauge round trip" begin
    U = gauge_configuration((4, 4, 4, 8); backend=BridgeBackend())
    # A loadable library without the ABI query must fail before initialization.
    @test_throws "lacks bridge_abi_version" BridgeContext(Libdl.dlpath(Base.libm_name), U)
    data = bridge_buffer(U)
    data[1, 2, 1, 2, 3, 4, 2] = 2 - 3im
    ctx = BridgeContext(only(ARGS), U)
    try
        to_bridge_native(U, ctx) do native
            @test bridge_buffer(to_bridge(native)) == data
            data[3, 1, 4, 3, 2, 1, 4] = -5 + 7im
            copy_bridge!(native, U)
            @test bridge_buffer(to_bridge(native)) == data
        end
    finally
        close(ctx)
    end
    @test !isopen(ctx)
end
