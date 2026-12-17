# Extended checks, run separately from runtests.jl on JACC threads or CUDA.
import JACC
JACC.@init_backend
using Gaugefields, Test
import LatticeMatrices as LM

function layout_links(U)
    return [LM.gather_and_bcast_matrix(u.U) for u in U]
end

function check_layout(U, ref, links, layout)
    @test all(u -> LM.lattice_layout(u.U) == layout, U)
    @test typeof(similar(U)) == typeof(U)
    actual = layout_links(U)
    # CUDA normalization can differ by roundoff between kernel specializations.
    err = maximum(maximum(abs, a - b) for (a, b) in zip(actual, links))
    tol = 64 * eps(real(eltype(U[1])))
    @test err <= tol
    @test measure_plaquette(U) ≈ measure_plaquette(ref) atol=tol
    @test measure_polyakov_loop(U) ≈ measure_polyakov_loop(ref) atol=tol
    dest = similar(ref)
    copy_configuration!(dest, U)
    @test layout_links(dest) == actual
    V = copy_configuration(U)
    @test typeof(V) == typeof(U)
    @test layout_links(V) == actual

    indices = ntuple(_ -> 1, length(U) + 2)
    V[1][indices...] = 2
    @test V[1][indices...] == 2
    @test U[1][indices...] == actual[1][indices...]
    copy_configuration!(V, ref)
    @test layout_links(V) == links
    for distance in (1, 2)
        shift = ntuple(i -> i == 1 ? distance : 0, length(U))
        moved = shift_U(V[1], shift)
        try
            @test moved[indices...] == links[1][1, 1, 1 + distance, indices[4:end]...]
        finally
            close(moved)
        end
    end
    if length(U) == 4
        rebuilt = from_bridge(to_bridge(U), U)
        @test typeof(rebuilt) == typeof(U)
        @test layout_links(rebuilt) == actual
    end
end

function exercise_layouts(d, T, layouts)
    dims = ntuple(_ -> 4, d)
    args = (; eltype=T, start=:hot, seed=555)
    ref = gauge_configuration(dims; args...)
    links = layout_links(ref)
    for layout in layouts
        @info "Checking links" d T layout
        @testset "$d dimensions, $T, $layout" begin
            cold = gauge_configuration(dims; layout, eltype=T)
            @test measure_plaquette(cold) ≈ 1
            U = gauge_configuration(dims; layout, args...)
            check_layout(U, ref, links, layout)
        end
    end
end

function layout_suite()
    components = (LM.StandardLayout(), LM.SiteFirstLayout(),
                  LM.BlockedLayout{8}(), LM.SplitComplexLayout{8}())
    layouts = (components..., LM.EvenOddLayout.(components)...)
    @testset "Link layouts on $(JACC.backend)" begin
        exercise_layouts(4, ComplexF64, layouts)
        for d in (2, 3)
            exercise_layouts(d, ComplexF64, layouts)
        end
        exercise_layouts(4, ComplexF32, (components[2], layouts[end]))
    end
end

layout_suite()
