# Additional portable formats, tested independently of the default suite.
import JACC
JACC.@init_backend
using Gaugefields, Test
import LatticeMatrices as LM

@testset "Portable formats and link layouts on $(JACC.backend)" begin
    mktempdir() do dir
        dims = (4,4,4,4)
        src = gauge_configuration(dims; layout=LM.BlockedLayout{16}(), start=:hot, seed=71)
        for format in (:nersc, :milc)
            path = joinpath(dir, "links.$format")
            save_configuration(path, src; format)
            layout = LM.EvenOddLayout(LM.SiteFirstLayout())
            dst = load_configuration(path; format, layout)
            @test all(u -> LM.lattice_layout(u.U) == layout, dst)
            for mu in 1:4
                original = LM.gather_and_bcast_matrix(src[mu].U)
                recovered = LM.gather_and_bcast_matrix(dst[mu].U)
                @test maximum(abs, original - recovered) <= 2e-6
                @test !LM.halo_is_dirty(dst[mu].U)
            end
        end
    end
end
