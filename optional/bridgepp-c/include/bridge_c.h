#ifndef BRIDGE_C_H
#define BRIDGE_C_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BridgeSolver BridgeSolver;
typedef struct BridgeField BridgeField;
enum BridgeFieldKind { BRIDGE_GAUGE = 1, BRIDGE_SPINOR = 2 };

enum BridgeStatus {
    BRIDGE_OK = 0,
    BRIDGE_INVALID_ARGUMENT = 1,
    BRIDGE_INVALID_STATE = 2,
    BRIDGE_NOT_CONVERGED = 3,
    BRIDGE_INTERNAL_ERROR = 4
};

/* This local query is safe before MPI or Bridge++ initialization. */
#define BRIDGE_ABI_VERSION 1
int bridge_abi_version(void);

/* Call once per process. All operations use MPI_COMM_WORLD in matching order.
   Axes are x,y,z,t. The product of grid[] must equal the number of ranks.
   QXS requires local sizes divisible by 4 in x and 2 in y. */
int bridge_init(const int lattice_size[4], const int grid[4]);
int bridge_local_geometry(int local_size[4], int origin[4]);

/* Each gauge[mu] holds 18 doubles per local site, with x varying fastest.
   Re U(row,col) at offset 2*(row + 3*col + 9*site), Im at offset +1.
   The solver copies the links. Boundary signs are +1 or -1. */
int bridge_solver_create(BridgeSolver **out, const double *const gauge[4],
                         double kappa, const int boundary[4],
                         int max_iterations, double relative_tolerance);
int bridge_solver_set_gauge(BridgeSolver *solver, const double *const gauge[4]);

/* One contiguous host buffer in standard Bridge++ Field_G order.
   Re U(row,col) at 2*(col + 3*row + 9*(site + local_volume*mu)), Im at +1.
   gauge_bytes must equal 72*local_volume*sizeof(double). No halos.
   These calls copy the buffer without transposing it. */
int bridge_solver_create_field_g(BridgeSolver **out, const double *gauge,
                                 size_t gauge_bytes, double kappa,
                                 const int boundary[4], int max_iterations,
                                 double relative_tolerance);
int bridge_solver_set_gauge_field_g(BridgeSolver *solver, const double *gauge,
                                    size_t gauge_bytes);

/* Spinors use the Chiral basis and have 24 doubles per site. Re at 2*(color + 3*spin + 12*site),
   Im at offset +1. Input and output may alias. All buffers are on the host. */
int bridge_apply(BridgeSolver *solver, double *out, const double *source);
/* Solve D x = b. Returns ||D x - b||/||b|| and Bridge++'s solver-specific
   count. On BRIDGE_NOT_CONVERGED the last iterate is returned. */
int bridge_solve(BridgeSolver *solver, double *solution, const double *source,
                 double *relative_residual, int *nconv);

/* Convert standard host storage to the active Bridge++ backend and back.
   Both lengths are in bytes. Native fields own their storage. */
int bridge_field_create(BridgeField **out, int kind, const double *data, size_t bytes);
int bridge_field_write(BridgeField *field, const double *data, size_t bytes);
int bridge_field_read(BridgeField *field, double *data, size_t bytes);
int bridge_field_destroy(BridgeField *field);

/* All methods solve Wilson D x = b. BiCGStab uses complex inner products
   unless explicitly marked REAL. Zero initialization selects BiCGStab. */
enum BridgeMethod {
    BRIDGE_BICGSTAB = 0, BRIDGE_CGNR = 1, BRIDGE_CGNE = 2,
    BRIDGE_GMRES = 3, BRIDGE_BICGSTAB_L = 4, BRIDGE_BICGSTAB_DS_L = 5,
    BRIDGE_BICGSTAB_IDS_L = 6, BRIDGE_BICGSTAB_REAL = 7, BRIDGE_FBICGSTAB = 8
};
enum BridgePreconditioner { BRIDGE_NONE = 0, BRIDGE_MIXED_PRECISION = 1 };
typedef struct BridgeSolverOptions {
    int method, preconditioner;
    int inner_method, inner_max_iterations;
    double inner_tolerance;
    int krylov_dim; /* GMRES(m) or BiCGStab(L) only. */
} BridgeSolverOptions;

/* Local query after initialization. Returns 1 for available combinations. */
int bridge_solver_supported(int method, int preconditioner, int inner_method);
int bridge_solver_create_native_ex(BridgeSolver **out, const BridgeField *gauge,
                                   double kappa, const int boundary[4],
                                   int max_iterations, double relative_tolerance,
                                   const BridgeSolverOptions *options);

/* The solver copies native gauge data. Native spinors must be distinct. */
int bridge_solver_create_native(BridgeSolver **out, const BridgeField *gauge,
                                double kappa, const int boundary[4],
                                int max_iterations, double relative_tolerance);
int bridge_solver_set_gauge_native(BridgeSolver *solver, const BridgeField *gauge);
int bridge_apply_native(BridgeSolver *solver, BridgeField *out, const BridgeField *source);
int bridge_solve_native(BridgeSolver *solver, BridgeField *out, const BridgeField *source,
                        double *relative_residual, int *nconv);

int bridge_solver_destroy(BridgeSolver *solver);
int bridge_shutdown(void);

#ifdef __cplusplus
}
#endif
#endif
