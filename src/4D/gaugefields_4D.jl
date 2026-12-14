#=
module Gaugefields_4D_module
    using LinearAlgebra
    import ..AbstractGaugefields_module:AbstractGaugefields,Shifted_Gaugefields,shift_U,
                        Adjoint_Gaugefields,set_wing_U!,Abstractfields,construct_staple!,clear_U!,
                        calculate_Plaquette
    import Base
    =#

abstract type Gaugefields_4D{NC} <: AbstractGaugefields{NC,4} end


include("./deprecated/wing/gaugefields_4D_wing.jl")
include("./deprecated/wing/gaugefields_4D_wing_Bfields.jl")
include("./nowing/gaugefields_4D_nowing.jl")
include("./nowing/gaugefields_4D_nowing_Bfields.jl")

# This deprecated type name is still imported by LatticeDiracOperators v1.
# Its communicator field is deliberately untyped, so defining the type does
# not load MPI.jl; calls into this implementation still require the MPI
# extension, which initializes MPI lazily on first use.
include("../../ext/deprecated/mpi/4D/gaugefields_4D_mpi_nowing.jl")

function __init__()
    @require MPI = "da04e1cc-30fd-572f-bb4f-1f8673147195" begin
        include("../../ext/deprecated/mpi/2D/gaugefields_2D_mpi_nowing.jl")
        include("../../ext/deprecated/mpi/4D/gaugefields_4D_mpi.jl")
        include("../../ext/deprecated/mpi/4D/gaugefields_4D_mpi_Bfields.jl")
        include("../../ext/deprecated/mpi/4D/gaugefields_4D_mpi_nowing_Bfields.jl")
        include("../../ext/deprecated/mpi/2D/TA_gaugefields_2D_mpi.jl")
        include("../../ext/deprecated/mpi/4D/TA_gaugefields_4D_mpi.jl")

        @eval begin
            _bridge_layout(a::Gaugefields_4D_wing_mpi) = (a.PEs, MPI.COMM_WORLD)
            substitute_U!(a::Gaugefields_4D_Bridge, b::Gaugefields_4D_wing_mpi) = _pack_bridge!(a, b)
            substitute_U!(a::Gaugefields_4D_wing_mpi, b::Gaugefields_4D_Bridge) = _unpack_bridge!(a, b)
        end

        Core.eval(parentmodule(@__MODULE__), quote
            import .AbstractGaugefields_module:
                Gaugefields_4D_wing_mpi,
                calc_rank_and_indices,
                barrier,
                setvalue!
            comm = AbstractGaugefields_module.comm
        end)
    end

    @require CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba" begin
        include("./deprecated/kernelfunctions/gaugefields_4D_cudakernels.jl")
        include("./deprecated/kernelfunctions/TA_gaugefields_4D_cudakernels.jl")
        include("./deprecated/kernelfunctions/linearalgebra_mul_NC_cuda.jl")
        include("./deprecated/kernelfunctions/linearalgebra_mul_NC3_cuda.jl")
    end

    #    @require JACC = "0979c8fe-16a4-4796-9b82-89a9f10403ea" begin

    #    end
end

using JACC





include("./deprecated/kernelfunctions/gaugefields_4D_kernels.jl")
include("./deprecated/gaugefields_4D_accelerator.jl")

include("./deprecated/kernelfunctions/gaugefields_4D_jacc.jl")
include("./deprecated/kernelfunctions/linearalgebra_mul_NC_jacc.jl")
include("./deprecated/kernelfunctions/linearalgebra_mul_NC3_jacc.jl")

include("./deprecated/kernelfunctions/gaugefields_4D_jacckernels.jl")



include("mpi_jacc/gaugefields_4D_MPILattice.jl")
include("bridge/gaugefields_4D_Bridge.jl")


function Base.size(U::Gaugefields_4D{NC}) where {NC}
    return NC, NC, U.NX, U.NY, U.NZ, U.NT
end




function clear_U!(U::Array{T,1}) where {T<:Gaugefields_4D}
    for μ = 1:4
        clear_U!(U[μ])
    end

end



#=
function calculate_Plaquet(U::Array{T,1}) where T <: Gaugefields_4D
    error("calculate_Plaquet is not implemented in type $(typeof(U)) ")
end
=#



#end
