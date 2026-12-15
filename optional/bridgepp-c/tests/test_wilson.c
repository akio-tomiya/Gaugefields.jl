#include "bridge_c.h"
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef EXTERNAL_MPI
#include <mpi.h>
#endif

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #expr); exit(1); \
} } while (0)
#define OK(call) CHECK((call) == BRIDGE_OK)

#ifdef TEST_QXS
// Exercise both within-tile and between-tile neighbors.
static const int L[4] = {8, 4, 4, 8};
#else
static const int L[4] = {4, 4, 4, 8};
#endif
static const int bc[4] = {1, 1, 1, -1};
static const double kappa = 0.09;

static int label(const int x[4]) {
    return x[0] + L[0]*(x[1] + L[1]*(x[2] + L[2]*x[3]));
}

static double complex spinor(const int x[4], int c, int s) {
    int i = c + 3*s + 12*label(x);
    return sin(.37*i) + I*cos(.13*i);
}

/* A cyclic permutation times diag(exp(i a), exp(-i a), 1) is in SU(3). */
static double complex link(const int x[4], int mu, int r, int c, int hot) {
    if (!hot) return r == c;
    if (c != (r + 1 + mu%2)%3) return 0;
    double a = .071*(label(x) + mu);
    return cexp(I*a*(r == 0 ? 1 : r == 1 ? -1 : 0));
}

/* Independent Wilson stencil in the Chiral representation. */
static double complex reference(const int x[4], int c, int s, int hot) {
    const int col[4][4] = {{3,2,1,0}, {3,2,1,0}, {2,3,0,1}, {2,3,0,1}};
    const double complex gamma[4][4] = {
        {-I,-I,I,I}, {-1,1,1,-1}, {-I,I,I,-I}, {-1,-1,-1,-1}
    };
    double complex v = spinor(x,c,s);
    for (int mu = 0; mu < 4; ++mu)
        for (int sign = -1; sign <= 1; sign += 2) {
            int y[4];
            memcpy(y, x, sizeof(y));
            y[mu] += sign;
            int phase = (y[mu] < 0 || y[mu] == L[mu]) ? bc[mu] : 1;
            y[mu] = (y[mu] + L[mu]) % L[mu];
            for (int j = 0; j < 3; ++j) {
                double complex u = sign == 1 ? link(x,mu,c,j,hot) : conj(link(y,mu,j,c,hot));
                v -= kappa*phase*u*(spinor(y,j,s) - sign*gamma[mu][s]*spinor(y,j,col[mu][s]));
            }
        }
    return v;
}

static void store(double *v, double complex z) {
    v[0] = creal(z);
    v[1] = cimag(z);
}

static double max_error(const double *a, const double *b, int n) {
    double err = 0;
    for (int i = 0; i < n; ++i) {
        CHECK(isfinite(a[i]));
        err = fmax(err, fabs(a[i] - b[i]));
    }
    return err;
}

int main(int argc, char **argv) {
    CHECK(bridge_abi_version() == BRIDGE_ABI_VERSION);
    int grid[4] = {1, 1, 1, 1};
    if (argc == 2) grid[3] = atoi(argv[1]);
    else if (argc == 5)
        for (int d = 0; d < 4; ++d) grid[d] = atoi(argv[d + 1]);
    else CHECK(argc == 1);
#ifdef EXTERNAL_MPI
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size > 1) {
        int different[4] = {L[0], L[1], L[2], rank ? L[3] : 2*L[3]};
        CHECK(bridge_init(different, grid) == BRIDGE_INVALID_ARGUMENT);
    }
#endif
#ifdef TEST_QXS
    const int partial_x[4] = {6, 4, 4, 8}, partial_y[4] = {8, 3, 4, 8};
    CHECK(bridge_init(partial_x, grid) == BRIDGE_INVALID_ARGUMENT);
    CHECK(bridge_init(partial_y, grid) == BRIDGE_INVALID_ARGUMENT);
#endif
    OK(bridge_init(L, grid));
    int local[4], origin[4];
    OK(bridge_local_geometry(local, origin));
    int volume = local[0]*local[1]*local[2]*local[3];
    int n = 24*volume;
    double *buf = calloc(4*18*volume + 3*n, sizeof(double));
    size_t gauge_bytes = 72 * sizeof(double) * volume;
    double *raw = malloc(gauge_bytes);
    CHECK(buf && raw);
    const double *u[4];
    for (int mu = 0; mu < 4; ++mu) u[mu] = buf + mu*18*volume;
    double *x = buf + 4*18*volume, *b = x+n, *y = b+n;
    BridgeSolver *solver = NULL;
    double res;
    int count;
    CHECK(bridge_solver_create_field_g(&solver, NULL, gauge_bytes, kappa, bc,
                                       500, 1e-12) == BRIDGE_INVALID_ARGUMENT);
    CHECK(bridge_solver_create_field_g(&solver, raw, gauge_bytes - sizeof(double),
                                       kappa, bc, 500, 1e-12) == BRIDGE_INVALID_ARGUMENT);
    CHECK(!solver);
    for (int hot = 0; hot <= 1; ++hot) {
        for (int site = 0; site < volume; ++site) {
            int pos[4], tmp = site;
            for (int d = 0; d < 4; ++d) {
                pos[d] = origin[d] + tmp%local[d];
                tmp /= local[d];
            }
            for (int mu = 0; mu < 4; ++mu)
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) {
                        double complex z = link(pos,mu,r,c,hot);
                        store(buf + 2*(r+3*c+9*(site+volume*mu)), z);
                        store(raw + 2*(c+3*r+9*(site+volume*mu)), z);
                    }
            for (int s = 0; s < 4; ++s)
                for (int c = 0; c < 3; ++c) {
                    int i = 2*(c+3*s+12*site);
                    store(x+i, spinor(pos,c,s));
                    store(b+i, reference(pos,c,s,hot));
                }
        }
        if (!hot) {
            OK(bridge_solver_create(&solver, u, kappa, bc, 500, 1e-12));
            CHECK(bridge_shutdown() == BRIDGE_INVALID_STATE);
        } else {
            OK(bridge_solver_set_gauge(solver, u));
        }
        OK(bridge_apply(solver, y, x));
        double err_d = max_error(y, b, n);
        OK(bridge_solve(solver, y, b, &res, &count));
        double err_x = max_error(y, x, n);
        printf("origin=(%d,%d,%d,%d) hot=%d D_error=%.3e x_error=%.3e residual=%.3e nconv=%d\n",
               origin[0], origin[1], origin[2], origin[3], hot, err_d, err_x, res, count);
        CHECK(err_d < 1e-13 && err_x < 1e-10 && res <= 1e-12 && count > 0);

        // Exercise both standard-buffer and backend-specific entry points.
        BridgeSolver *native = NULL;
        OK(bridge_solver_create_field_g(&native, raw, gauge_bytes, kappa, bc, 500, 1e-12));
        OK(bridge_solver_set_gauge_field_g(solver, raw, gauge_bytes));
        BridgeField *g = NULL, *src = NULL, *dst = NULL;
        size_t spin_bytes = n * sizeof(double);
        CHECK(bridge_field_create(&g, BRIDGE_GAUGE, raw, spin_bytes) == BRIDGE_INVALID_ARGUMENT);
        OK(bridge_field_create(&g, BRIDGE_GAUGE, raw, gauge_bytes));
        OK(bridge_field_create(&src, BRIDGE_SPINOR, x, spin_bytes));
        OK(bridge_field_create(&dst, BRIDGE_SPINOR, x, spin_bytes));
        double *restored = malloc(gauge_bytes);
        CHECK(restored);
        OK(bridge_field_read(g, restored, gauge_bytes));
        CHECK(memcmp(raw, restored, gauge_bytes) == 0);

        BridgeSolverOptions opts = {0};
        BridgeSolver *selected = NULL;
        opts.method = -1;
        CHECK(bridge_solver_create_native_ex(&selected, g, kappa, bc, 500, 1e-12, &opts)
              == BRIDGE_INVALID_ARGUMENT);
        CHECK(!selected);
        if (volume < L[0]*L[1]*L[2]*L[3]) {
            opts.method = label(origin) ? BRIDGE_CGNR : BRIDGE_BICGSTAB;
            CHECK(bridge_solver_create_native_ex(&selected, g, kappa, bc, 500, 1e-12, &opts)
                  == BRIDGE_INVALID_ARGUMENT);
            CHECK(!selected);
        }
        CHECK(bridge_solver_supported(BRIDGE_CGNR, BRIDGE_NONE, 0));
#ifdef TEST_QXS
        CHECK(bridge_solver_supported(BRIDGE_FBICGSTAB, BRIDGE_MIXED_PRECISION,
                                      BRIDGE_BICGSTAB) == (local[1] % 4 == 0));
#endif
        // Exercise both inner solvers for flexible BiCGStab.
        for (int m = 0; m <= BRIDGE_FBICGSTAB + 1; ++m) {
            int mixed = m >= BRIDGE_FBICGSTAB;
            opts = (BridgeSolverOptions){.method = mixed ? BRIDGE_FBICGSTAB : m};
            if (mixed) {
                opts.preconditioner = BRIDGE_MIXED_PRECISION;
                opts.inner_method = m - BRIDGE_FBICGSTAB;
                opts.inner_max_iterations = 80;
                opts.inner_tolerance = 1e-4;
            }
            if (m >= BRIDGE_GMRES && m <= BRIDGE_BICGSTAB_IDS_L)
                opts.krylov_dim = m == BRIDGE_GMRES ? 8 : 2;
            if (!bridge_solver_supported(opts.method, opts.preconditioner, opts.inner_method))
                continue;
            OK(bridge_solver_create_native_ex(&selected, g, kappa, bc, 500, 1e-12, &opts));
            OK(bridge_solver_set_gauge_native(selected, g));
            int rc = bridge_solve(selected, y, b, &res, &count);
            printf("method=%d inner=%d hot=%d rc=%d residual=%.3e count=%d\n",
                   opts.method, opts.inner_method, hot, rc, res, count);
            fflush(stdout);
            CHECK(rc == BRIDGE_OK && res <= 1e-12 && count > 0);
            CHECK(max_error(y, x, n) < 1e-10);
            OK(bridge_apply(selected, y, x));
            CHECK(max_error(y, b, n) < 1e-13);
            OK(bridge_solver_destroy(selected));
            OK(bridge_solver_create_native_ex(&selected, g, kappa, bc, 1, 1e-12, &opts));
            CHECK(bridge_solve(selected, y, b, &res, &count) == BRIDGE_NOT_CONVERGED);
            CHECK(res > 1e-12 && count > 0);
            OK(bridge_solver_destroy(selected));
        }

        BridgeSolver *packed = NULL;
        OK(bridge_solver_create_native(&packed, g, kappa, bc, 500, 1e-12));
        CHECK(bridge_solver_set_gauge_native(packed, src) == BRIDGE_INVALID_ARGUMENT);
        CHECK(bridge_apply_native(packed, src, src) == BRIDGE_INVALID_ARGUMENT);
        OK(bridge_apply_native(packed, dst, src));
        OK(bridge_field_read(dst, y, spin_bytes));
        CHECK(max_error(y, b, n) < 1e-13);
        // With vanishing links the Wilson operator is the identity.
        memset(raw, 0, gauge_bytes);
        OK(bridge_field_write(g, raw, gauge_bytes));
        OK(bridge_solver_set_gauge_native(packed, g));
        OK(bridge_apply_native(packed, dst, src));
        OK(bridge_field_read(dst, y, spin_bytes));
        CHECK(max_error(y, x, n) < 1e-13);
        OK(bridge_solver_set_gauge_field_g(solver, raw, gauge_bytes));
        OK(bridge_apply(solver, y, x));
        CHECK(max_error(y, x, n) < 1e-13);
        OK(bridge_solver_set_gauge_field_g(solver, restored, gauge_bytes));
        OK(bridge_field_write(g, restored, gauge_bytes));
        OK(bridge_solver_set_gauge_native(packed, g));
        OK(bridge_field_read(g, raw, gauge_bytes));
        CHECK(memcmp(raw, restored, gauge_bytes) == 0);
        memset(raw, 0, gauge_bytes);
        OK(bridge_field_destroy(g));
        free(restored);
        OK(bridge_field_read(src, y, spin_bytes));
        CHECK(memcmp(x, y, spin_bytes) == 0);
        OK(bridge_field_write(src, b, spin_bytes));
        OK(bridge_solve_native(packed, dst, src, &res, &count));
        OK(bridge_field_read(dst, y, spin_bytes));
        CHECK(max_error(y, x, n) < 1e-10 && res <= 1e-12 && count > 0);
        OK(bridge_solver_destroy(packed));
        OK(bridge_field_destroy(src));
        OK(bridge_field_destroy(dst));
        CHECK(bridge_solver_set_gauge_field_g(solver, NULL, gauge_bytes)
              == BRIDGE_INVALID_ARGUMENT);
        // A bad length on just one rank must reject the update on every rank.
        size_t bad_size = label(origin) == 0 ? gauge_bytes + sizeof(double) : gauge_bytes;
        CHECK(bridge_solver_set_gauge_field_g(solver, raw, bad_size)
              == BRIDGE_INVALID_ARGUMENT);
        OK(bridge_apply(native, y, x));
        CHECK(max_error(y, b, n) < 1e-13);
        OK(bridge_apply(solver, y, x));
        CHECK(max_error(y, b, n) < 1e-13);
        OK(bridge_solve(native, y, b, &res, &count));
        CHECK(max_error(y, x, n) < 1e-10 && res <= 1e-12 && count > 0);
        OK(bridge_solver_destroy(native));
    }
    BridgeSolver *short_run = NULL;
    OK(bridge_solver_create(&short_run, u, .06, bc, 1, 1e-12));
    CHECK(bridge_solve(short_run, y, b, &res, &count) == BRIDGE_NOT_CONVERGED);
    CHECK(res > 1e-12);
    OK(bridge_solver_destroy(short_run));
    memset(b, 0, n*sizeof(double));
    OK(bridge_solve(solver, y, b, &res, &count));
    CHECK(res == 0 && count == 0 && max_error(y, b, n) == 0);
    OK(bridge_solver_destroy(solver));
    BridgeField *last = NULL;
    OK(bridge_field_create(&last, BRIDGE_GAUGE, raw, gauge_bytes));
    CHECK(bridge_shutdown() == BRIDGE_INVALID_STATE);
    OK(bridge_field_destroy(last));
    free(raw);
    free(buf);
    OK(bridge_shutdown());
#ifdef EXTERNAL_MPI
    int done;
    MPI_Finalized(&done);
    CHECK(!done);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
#endif
    return 0;
}
