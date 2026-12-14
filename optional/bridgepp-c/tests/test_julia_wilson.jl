import JACC
JACC.@init_backend
using Gaugefields, LatticeDiracOperators, LinearAlgebra, MPI, Test

MPI.Initialized() || MPI.Init()
comm = MPI.COMM_WORLD
lib = only(ARGS)
grid = (1, 1, 1, MPI.Comm_size(comm))
κ, tol = 0.12, 1e-12

U = gauge_configuration((4, 4, 4, 8); process_grid=grid, start=:hot, seed=31)
xtrue = Initialize_pseudofermion_fields(U[1], "Wilson")
gauss_distribution_fermion!(xtrue; seed=23)
D = Dirac_operator(U, xtrue, Dict("Dirac_operator"=>"Wilson", "κ"=>κ))
rhs = similar(xtrue)
mul!(rhs, D, xtrue)

rhs_bridge = to_bridge(rhs)
solution_bridge = similar(rhs_bridge)
clear_fermion!(solution_bridge)

ctx = BridgeContext(lib, U)
G = to_bridge_native(U, ctx)
solver = BridgeSolver(G; solver=:BiCGStab, kappa=κ, tolerance=tol)
result = solve!(solution_bridge, solver, rhs_bridge)

close(solver)
close(G)
close(ctx)

function relerr(a, ref)
    u, v = bridge_buffer(to_bridge(a)), bridge_buffer(to_bridge(ref))
    norm2(z) = MPI.Allreduce(sum(abs2, z), +, comm)
    sqrt(norm2(u - v) / norm2(v))
end

# Allocate a JuliaQCD field and copy the computed solution into it.
solution = similar(rhs)
substitute_fermion!(solution, solution_bridge)
check = similar(rhs)
mul!(check, D, solution)
residual = relerr(check, rhs)
error_x = relerr(solution, xtrue)
if MPI.Comm_rank(comm) == 0
    @show result residual error_x
end
@test result.converged && result.residual <= tol
@test residual <= tol
@test error_x < 1e-10
