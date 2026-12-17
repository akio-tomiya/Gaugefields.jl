# Optional end-to-end checks, run separately from runtests.jl.
import JACC
JACC.@init_backend
using Gaugefields, Test
import LatticeMatrices as LM

function snapshot(U)
    return [LM.gather_and_bcast_matrix(u.U) for u in U]
end

function trajectory(U)
    action = GaugeAction(U)
    loops = make_loops_fromname("plaquette", Dim=4)
    append!(loops, loops')
    push!(action, 5.7, loops)
    force = gauge_momenta(U)
    md_force!(force, action, U, md_action_workspace(action, U))
    f = [LM.gather_and_bcast_matrix(p.a) for p in force]
    smeared = SmearedGaugeAction(action, StoutSmearing(rho=0.1))
    md_force!(force, smeared, U, md_action_workspace(smeared, U))
    append!(f, [LM.gather_and_bcast_matrix(g.a) for g in force])
    p = gaussian_momenta(U; seed=1133)
    @test all(x -> x.a isa LM.LatticeMatrix_standard, p)
    driver = md_driver(U, action; steps=2, trajectory_length=0.02, integrator=QPQ())
    result = md_trajectory!(U, p, driver)
    return f, snapshot(U), result.delta_hamiltonian
end

function dynamics_suite(T, layouts)
    dims = (4,4,4,4)
    ref = gauge_configuration(dims; start=:hot, eltype=T, seed=555)
    links = snapshot(ref)
    stout = snapshot(smear(ref, StoutSmearing(rho=0.1)))
    ref_force, ref_links, ref_delta = trajectory(copy_configuration(ref))
    tol = T == ComplexF32 ? 5e-5 : 5e-12
    mktempdir() do dir
        path = joinpath(dir, "gauge.jld2")
        save_configuration(path, ref)
        for layout in layouts
            @testset "$layout $T" begin
                U = load_configuration(path; layout)
                @test snapshot(U) == links
                @test all(u -> LM.lattice_layout(u.U) == layout, U)
                save_configuration(path, U)
                @test snapshot(load_configuration(path)) == links
                V = smear(U, StoutSmearing(rho=0.1))
                @test typeof(V) == typeof(U)
                @test all(isapprox.(snapshot(V), stout; atol=tol, rtol=tol))
                force, updated, delta = trajectory(U)
                @test all(isapprox.(force, ref_force; atol=tol, rtol=tol))
                err = maximum(maximum(abs, a-b) for (a,b) in zip(updated,ref_links))
                @test err <= tol
                @test delta ≈ ref_delta atol=(T == ComplexF32 ? 1e-4 : 1e-10)
                println("MD,$T,$layout,$err,$delta,$ref_delta")
                flush(stdout)
            end
        end
    end
end

@testset "Layout I/O, stout smearing, forces and MD on $(JACC.backend)" begin
    packed = LM.EvenOddLayout(LM.SplitComplexLayout{32}())
    dynamics_suite(ComplexF64, (packed, LM.SiteFirstLayout()))
    dynamics_suite(ComplexF32, (packed,))
end

@testset "Packed smearing cache" begin
    dims = (4, 4, 4, 4)
    U = gauge_configuration(dims; layout=LM.SiteFirstLayout(), start=:hot, seed=42)
    V = similar(U)
    dU = similar(U)
    cache = LinkSmearingCache(U, StoutSmearing(rho=0.1))
    @test_throws ArgumentError link_smear!(U, U, cache)
    @test_throws ArgumentError link_smear_pullback!(dU, V, U, cache)
    link_smear!(V, U, cache)
    @test_throws ArgumentError link_smear_pullback!(U, V, U, cache)
    @test_throws ArgumentError link_smear_pullback!(dU, V, copy_configuration(U), cache)
    U[1][1, 1, 1, 1, 1, 1] = 1.0
    @test_throws ArgumentError link_smear_pullback!(dU, V, U, cache)
    @test link_smear!(V, U, cache) === V
    @test link_smear_pullback!(dU, V, U, cache) === dU
    @test isfinite(measure_plaquette(dU))
end
