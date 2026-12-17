# Optional CPU/GPU regression. For MPI, initialize MPI before including this file.
import JACC
JACC.@init_backend
using Gaugefields, LinearAlgebra, Test
import LatticeMatrices as LM

const GF = Gaugefields.AbstractGaugefields_module
const GA = Gaugefields.GaugeAction_module
const Path4 = GF.Wilsonline{4}

function reference_sum!(dest, paths, U, work)
    GF.clear_U!(dest)
    for path in paths
        GF.evaluate_gaugelinks!(work[4], path, U, work[1:3])
        @test !LM.halo_is_dirty(work[4].U)
        GF.add_U!(dest, work[4])
    end
end

function check_field(actual, reference, shifted_result)
    @test LM.halo_is_dirty(actual.U) == LM.halo_is_dirty(reference.U)
    expected = LM.gather_and_bcast_matrix(reference.U)
    @test maximum(abs, LM.gather_and_bcast_matrix(actual.U) - expected) == 0
    shifted = GF.shift_U(actual, 4)
    try
        GF.substitute_U!(shifted_result, shifted)
    finally
        close(shifted)
    end
    shifted_expected = circshift(expected, (0, 0, 0, 0, 0, -1))
    @test maximum(abs, LM.gather_and_bcast_matrix(shifted_result.U) - shifted_expected) == 0
end

function check_paths(layout)
    U = gauge_configuration((4, 4, 4, 8); colors=3, halo=1, layout, start=:hot, seed=555)
    @info "Wilson paths" layout grid=U[1].U.dims
    action = GaugeAction(U)
    loops = make_loops_fromname("plaquette", Dim=4)
    append!(loops, loops')
    push!(action, 5.5, loops)
    term = only(action.dataset)
    work, control = similar(U), similar(U)
    actual, reference, shifted_result, total = similar(U)
    line = GF.Wilsonline
    wide = line([(1, -3)])
    mixed = [line(), line([(1, -1)]), line([(2, 1), (1, -1)]),
             wide, loops[1]', line([(2, 3), (1, 2)])]
    # Empty sums and identity paths need no product buffers.
    minimal = Vector{eltype(U)}(undef, 4)
    minimal[4] = work[4]
    for paths in (Path4[], [line()])
        reference_sum!(reference, paths, U, control)
        GF.evaluate_gaugelinks!(actual, paths, U, minimal)
        check_field(actual, reference, shifted_result)
    end
    for paths in (mixed, [wide, wide'], term.closedloops, term.staples...)
        reference_sum!(reference, paths, U, control)
        epoch = LM.halo_epochs(work[4].U)
        GF.evaluate_gaugelinks!(actual, paths, U, work)
        if all(p -> length(p) in (3, 4), paths)
            @test LM.halo_epochs(work[4].U) == epoch
        end
        check_field(actual, reference, shifted_result)
    end

    # The first long shift owns scratch storage even if the next link fails.
    bad = line([GF.GLink{4}(1, (2, 0, 0, 0)), GF.GLink{4}(5, (0, 0, 0, 0)),
                GF.GLink{4}(2, (0, 0, 0, 0))])
    @test_throws BoundsError GF.evaluate_gaugelinks!(actual, [bad], U, work)
    @test LM.scratch_inuse(U[1].U.temps) == 0

    # An aliased output must follow the original order of copies and additions.
    reference_sum!(control[4], loops, U, control)
    GF.evaluate_gaugelinks!(work[4], loops, U, work)
    check_field(work[4], control[4], shifted_result)

    force, expected = gauge_momenta(U), gauge_momenta(U)
    shifted_force = similar(force[1].a)
    workspace = md_action_workspace(action, U)
    for iteration in 1:3
        md_force!(force, action, U, workspace)
        for mu in 0:4
            paths = mu == 0 ? term.closedloops : term.staples[mu]
            reference_sum!(total, paths, U, control)
            GF.clear_U!(reference)
            GF.add_U!(reference, term.β, total)
            GF.set_wing_U!(reference)
            if mu == 0
                GA.evaluate_GaugeAction_untraced!(actual, action, U)
                @test GA.evaluate_GaugeAction(action, U) ≈ tr(reference)
            else
                GA.calc_dSdUμ!(actual, action, mu, U)
                Gaugefields.clear_U!(expected[mu])
                Gaugefields.Traceless_antihermitian_product_add!(
                    expected[mu], -1 / U[1].NC, U[mu], reference, workspace.force_work,
                )
                f = LM.gather_and_bcast_matrix(force[mu].a)
                ref = LM.gather_and_bcast_matrix(expected[mu].a)
                @test maximum(abs, f - ref) == 0
                LM.with_shifted_lattice(force[mu].a, (0, 0, 0, 1)) do moved
                    LM.substitute!(shifted_force, moved)
                end
                tf = LM.gather_and_bcast_matrix(shifted_force)
                @test maximum(abs, tf - circshift(ref, (0, 0, 0, 0, 0, -1))) == 0
            end
            @test !LM.halo_is_dirty(actual.U)
            check_field(actual, reference, shifted_result)
        end
        @test all(u -> LM.scratch_inuse(u.U.temps) == 0, (U..., work..., control..., actual))
        @test !any(action._temp_U._data._flagusing)
    end
end

@testset "Wilson path sums on $(JACC.backend)" begin
    for layout in (nothing, LM.EvenOddLayout(), LM.EvenOddLayout(LM.SplitComplexLayout{32}()))
        @testset "$layout" begin
            check_paths(layout)
        end
    end
end
