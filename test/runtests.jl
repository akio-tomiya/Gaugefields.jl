import JACC
JACC.@init_backend

using Gaugefields
using Test
using Random

include("heatbath_su2_regressions.jl")
include("heatbath_su2_backends.jl")
include("float32_precision.jl")
include("float32_dynamics.jl")
include("nersc_io.jl")
include("milc_io.jl")
include("bridge_gaugefields.jl")
import Wilsonloop: loops_staple

@testset "High-level API" begin
    include("high_level_api.jl")
end

@testset "LCNN reference implementation" begin
    include("lcnn_reference.jl")
end

include("lcnn_luxcore.jl")

# Keep forward and loss checks in the default suite. See test/README.md.
const TEST_LCNN_GRADIENTS = lowercase(get(ENV, "GAUGEFIELDS_TEST_LCNN_GRADIENTS", "false")) in
    ("1", "true", "yes", "on")
if TEST_LCNN_GRADIENTS
    include("lcnn_enzyme.jl")
end
include("lcnn_training.jl")

@testset "Normalized HYP smearing" begin
    include("nhyp_smearing.jl")
end

@testset "Native UV smearing" begin
    include("uv_smearing.jl")
end

@testset "Molecular dynamics driver" begin
    include("md_driver.jl")
end

include("performance_feedback.jl")
include("smearing_output_lifetime.jl")
test_smearing_output_lifetime()

@testset "Enzyme molecular dynamics" begin
    include("enzyme_md.jl")
end


@testset "LatticeMatrices compatibility" begin
    include("latticematrices_compat.jl")
end

if lowercase(get(ENV, "GAUGEFIELDS_TEST_GAUGE_FIXING", "false")) in ("1", "true", "yes", "on")
    @testset "LatticeMatrices gauge fixing" begin
        include("gaugefixing_lm.jl")
    end

    include("gaugefixing_fused.jl")

    @testset "Gauge-fixing backend agreement" begin
        include("gaugefixing_backends.jl")
    end
end

if Sys.iswindows()
    @info "Skipping ILDG I/O tests on Windows pending a CLIME binary-mode fix"
else
    @testset "ILDG I/O" begin
        include("ildg_io.jl")
    end
end

@testset "3D LatticeMatrices compatibility" begin
    include("MPIJACCtest/three_dimensional.jl")
end


const GAUGEFIELDS_TEST_TOLERANCE = 1e-1

#=
@testset "Ising field" begin
    println("Ising field")
    include("Isingtest.jl")
end
=#

@testset "Bfield HMC" begin
    println("Bfield HMC")
    include("Btest/sample_dynB.jl")
end

@testset "Bfield Gradient flow" begin
    println("Bfield Gradient flow")
    include("Btest/gradientflow_general_B.jl")
end

@testset "Bfield physical invariants" begin
    include("Btest/physical_invariants.jl")
    include("Btest/regressions.jl")
    include("Btest/gradientflow_regressions.jl")
end

@testset "Initialization" begin
    println("Initialization")
    include("init.jl")
end

@testset "SUN embedded instanton helpers" begin
    println("SUN embedded instanton helpers")
    include("sun_embedded_instanton.jl")
end



@testset "HMC nowing" begin
    println("HMC nowing")
    include("HMC_test_nowing.jl")
end

@testset "HMCstout nowing" begin
    println("HMCstout nowing")
    include("HMCstout_test_nowing.jl")
end


@testset "gradientflow_general" begin
    println("gradientflow with general action")
    include("gradientflow_general.jl")
end

@testset "gradientflow nowing" begin
    println("gradientflow nowing")
    include("gradientflow_test_nowing.jl")
end


@testset "gradientflow" begin
    println("gradientflow")
    include("gradientflow_test.jl")
end




@testset "HMC" begin
    println("HMC")
    include("HMC_test.jl")
end



@testset "heatbath" begin
    println("heatbath")
    include("heatbath_coloring.jl")
    include("su2update_allocationfree.jl")
    include("su3update_allocationfree.jl")
    include("overrelaxation_allocationfree.jl")
    include("heatbathtest.jl")
end


@testset "heatbath nowing" begin
    println("heatbath nowing")
    include("heatbathtest_nowing.jl")
end

@testset "heatbath_bare" begin
    println("heatbath_bare")
    include("heatbathtest_bare.jl")
end


@testset "heatbath with plaq and rect actions" begin
    println("heatbath with plaq and rect actions")
    include("heatbathtest_general.jl")
end

@testset "overrelaxation microcanonical regression" begin
    println("overrelaxation microcanonical regression")
    include("overrelaxation_microcanonical.jl")
end











@testset "ScalarNN" begin
    println("Scalar neural networks")
    include("scalarnn.jl")
end



#@testset "Accel test" begin
#    include("./gputests/runtests.jl")
#end


@testset "Gaugefields.jl" begin
    # Write your tests here.
end
