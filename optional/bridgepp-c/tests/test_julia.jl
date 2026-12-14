# Run in a Julia environment containing Gaugefields, LatticeDiracOperators, JACC and MPI.
import JACC
JACC.@init_backend
using MPI, LinearAlgebra
using Gaugefields, LatticeDiracOperators, Test, Libdl

MPI.Initialized() || MPI.Init()
const lib = abspath(only(ARGS))
const Handle = Ptr{Cvoid}

function check_solver(g, x, y, gauge, source)
    h = Ref{Handle}(C_NULL)
    bc = Cint[1, 1, 1, -1]
    @test ccall((:bridge_solver_create_native, lib), Cint,
        (Ref{Handle}, Handle, Cdouble, Ptr{Cint}, Cint, Cdouble),
        h, bridge_handle(g), 0.07, bc, 500, 1e-12) == 0
    try
        @test ccall((:bridge_apply_native, lib), Cint, (Handle, Handle, Handle),
                    h[], bridge_handle(y), bridge_handle(x)) == 0
        rhs = bridge_buffer(to_bridge(y))
        result = similar(rhs)
        raw = bridge_buffer(gauge)
        @test ccall((:bridge_solver_set_gauge_field_g, lib), Cint,
                    (Handle, Ptr{ComplexF64}, Csize_t), h[], raw, sizeof(raw)) == 0
        @test ccall((:bridge_apply, lib), Cint,
                    (Handle, Ptr{ComplexF64}, Ptr{ComplexF64}),
                    h[], result, bridge_buffer(source)) == 0
        @test result ≈ rhs rtol=1e-13
        residual, iterations = Ref{Cdouble}(), Ref{Cint}()
        @test ccall((:bridge_solve_native, lib), Cint,
            (Handle, Handle, Handle, Ref{Cdouble}, Ref{Cint}),
            h[], bridge_handle(x), bridge_handle(y), residual, iterations) == 0
        @test residual[] <= 1e-12 && iterations[] > 0
        @test bridge_buffer(to_bridge(x)) ≈ bridge_buffer(source) rtol=1e-10
    finally
        @test ccall((:bridge_solver_destroy, lib), Cint, (Handle,), h[]) == 0
    end
end

function test_solver_selection(g, x, y, source)
    ctx = g.context
    configs = bridge_solvers(ctx)
    @test any(c -> c.solver == :BiCGStab, configs)
    @test any(c -> c.solver == :CGNR, configs)
    @test_throws ArgumentError BridgeSolver(g; kappa=0.07, solver=:unknown)
    @test_throws ArgumentError BridgeSolver(g; kappa=0.07, inner_precision=Float32)
    @test_throws ArgumentError BridgeSolver(g; kappa=0.07, boundary=(1, 1, 1, 0))
    if MPI.Comm_size(MPI.COMM_WORLD) > 1
        method = iszero(MPI.Comm_rank(MPI.COMM_WORLD)) ? :CGNR : :BiCGStab
        @test_throws ArgumentError BridgeSolver(g; kappa=0.07, solver=method)
        limit = iszero(MPI.Comm_rank(MPI.COMM_WORLD)) ? typemax(Int64) : 500
        @test_throws ArgumentError BridgeSolver(g; kappa=0.07, maxiter=limit)
    end
    for config in configs
        BridgeSolver(g; kappa=0.07, config...) do s
            @test isopen(s)
            @test_throws ArgumentError deepcopy(s)
            @test_throws ArgumentError mul!(x, s, x)
            @test set_gauge!(s, g) === s
            copy_bridge!(x, source)
            @test mul!(y, s, x) === y
            result = solve!(x, s, y)
            @test result.converged && result.residual <= 1e-12 && result.nconv > 0
            @test bridge_buffer(to_bridge(x)) ≈ bridge_buffer(source) rtol=1e-10
            rhs, dest = to_bridge(y), to_bridge(x)
            @test mul!(dest, s, source) === dest
            @test bridge_buffer(dest) ≈ bridge_buffer(rhs) rtol=1e-13
            @test solve!(dest, s, rhs).converged
            @test bridge_buffer(dest) ≈ bridge_buffer(source) rtol=1e-10
        end
    end
    s = BridgeSolver(g; kappa=0.07, maxiter=1)
    try
        r = solve!(x, s, y)
        @test !r.converged && r.residual > 1e-12
    finally
        close(s)
    end
    @test !isopen(s)
    @test_throws ArgumentError solve!(x, s, y)
end

@testset "Julia standard and native fields" begin
    nranks = MPI.Comm_size(MPI.COMM_WORLD)
    grid = nranks == 4 ? (2, 2, 1, 1) : (1, 1, 1, nranks)
    # Keep the local x and y dimensions divisible by the QXS tile dimensions.
    U = gauge_configuration((4 * grid[1], 4 * grid[2], 4, 8); process_grid=grid, start=:hot, seed=31)
    gauge = to_bridge(U)
    x = Initialize_pseudofermion_fields(U[1], "Wilson")
    gauss_distribution_fermion!(x; seed=23)
    source = to_bridge(x)
    zero_field = Initialize_pseudofermion_fields(gauge[1], "Wilson")
    @test parentmodule(BridgeContext) === Gaugefields.BridgePP
    @test parentmodule(BridgeSolver) === LatticeDiracOperators
    @test !(lib in Libdl.dllist())
    if nranks > 1
        # A missing file on one rank must be reported before collective setup.
        path = iszero(MPI.Comm_rank(MPI.COMM_WORLD)) ? lib * ".missing" : lib
        @test_throws Exception BridgeContext(path, U)
    end
    ctx = BridgeContext(relpath(lib), U)
    try
        @test ctx.library_path == lib
        attached = BridgeContext(lib, gauge; initialize=false)
        close(attached)
        @test isopen(ctx)
        to_bridge_native(U, ctx) do g
            @test_throws ArgumentError close(ctx)
            @test bridge_buffer(to_bridge(g)) == bridge_buffer(gauge)
            @test_throws ArgumentError copy_bridge!(g, source)
            to_bridge_native(x, ctx) do src
                @test bridge_buffer(to_bridge(src)) == bridge_buffer(source)
                copy_bridge!(src, zero_field)
                @test iszero(bridge_buffer(to_bridge(src)))
                copy_bridge!(src, source)
                to_bridge_native(zero_field, ctx) do dst
                    check_solver(g, src, dst, gauge, source)
                    test_solver_selection(g, src, dst, source)
                end
            end
            close(g)
            @test_throws ArgumentError bridge_handle(g)
        end
    finally
        close(ctx)
    end
    @test !isopen(ctx)
    @test !MPI.Finalized()
end
