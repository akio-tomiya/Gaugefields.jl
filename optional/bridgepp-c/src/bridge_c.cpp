#include "bridge_c.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>
#include <mpi.h>
#include <omp.h>
#include "Field/field_F.h"
#include "bridge_setup.h"
#undef Nc
#ifdef USE_ALT_QXS
#include "lib_alt_QXS/Field/afield.h"
#include "lib_alt_QXS/Field/afield-inc.h"
#include "lib_alt_QXS/Fopr/afopr_Wilson.h"
// The gauge boundary helpers use the selected double-precision SIMD headers.
#define VLEN VLEND
#define VLENX VLENXD
#define VLENY VLENYD
using real_t = double;
#include "lib_alt_QXS/inline/vsimd_double-inc.h"
#include "lib_alt_QXS/inline/vsimd_common_double-inc.h"
#include "lib_alt_QXS/Field/afield_Gauge-inc.h"
#undef VLEN
#undef VLENX
#undef VLENY
using NativeField = AField<double, QXS>;
#elif defined(USE_ALT_ACCEL)
#include <openacc.h>
#include "lib_alt_Accel/Field/afield.h"
#include "lib_alt_Accel/Field/afield-inc.h"
#include "lib_alt_Accel/Fopr/afopr_Wilson.h"
using NativeField = AField<double, ACCEL>;
#endif

#if defined(USE_ALT_QXS) || defined(USE_ALT_ACCEL)
#define BRIDGE_PACKED_FIELDS
#include "lib_alt/Solver/asolver_BiCGStab_Cmplx.h"
#include "lib_alt/Solver/asolver_CGNR.h"
#include "lib_alt/Solver/asolver_FBiCGStab.h"
#include "lib_alt/Solver/aprecond_Mixedprec.h"
using SingleField = AField<float, NativeField::IMPL>;
using Mixed = APrecond_Mixedprec<NativeField, SingleField>;
using NativeIndex = AIndex_lex<double, NativeField::IMPL>;
struct Wilson : AFopr_Wilson<NativeField> {
    using AFopr_Wilson<NativeField>::AFopr_Wilson;
    void set_native(Field_G& host, const NativeField& packed) {
        m_conf = &host;
#ifdef USE_ALT_QXS
#pragma omp parallel
        {
            // Match set_config_impl without changing the caller's links.
            m_U.copy(packed);
            QXS_Gauge::set_boundary(m_U, m_boundary);
        }
#else
        m_U.copy(packed);
#endif
    }
};
using LinearSolver = ASolver<NativeField>;
#else
#include "Fopr/fopr_Wilson.h"
#include "Solver/solver.h"
using NativeField = Field;
using Wilson = Fopr_Wilson;
using LinearSolver = Solver;
#endif

namespace {
enum class State { fresh, active, closed };
State state = State::fresh;
bool owns_mpi = false;
int live_solvers = 0, live_fields = 0;

bool all_ranks(bool valid) {
    int local = valid, global = 0;
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return global != 0;
}

template<class T, size_t N>
bool same_on_all_ranks(const T (&values)[N], MPI_Datatype type) {
    T root[N];
    std::copy_n(values, N, root);
    MPI_Bcast(root, N, type, 0, MPI_COMM_WORLD);
    return all_ranks(std::equal(values, values + N, root));
}

bool valid_size(int kind, size_t bytes) {
    return (kind == BRIDGE_GAUGE || kind == BRIDGE_SPINOR) &&
           bytes == (kind == BRIDGE_GAUGE ? 72 : 24) * sizeof(double) * CommonParameters::Nvol();
}
} // namespace

struct BridgeField {
    int kind;
    Field host;
#ifdef BRIDGE_PACKED_FIELDS
    NativeField packed;
    NativeIndex index;
    NativeField& native() { return packed; }
    const NativeField& native() const { return packed; }
#else
    NativeField& native() { return host; }
    const NativeField& native() const { return host; }
#endif

    explicit BridgeField(int k) : kind(k),
        host(k == BRIDGE_GAUGE ? 18 : 24, CommonParameters::Nvol(), k == BRIDGE_GAUGE ? 4 : 1) {
#ifdef BRIDGE_PACKED_FIELDS
        packed.reset(host.nin(), host.nvol(), host.nex());
#endif
    }

    void write(const double *data) {
        std::copy_n(data, host.ntot(), host.ptr(0));
#ifdef BRIDGE_PACKED_FIELDS
        if (kind == BRIDGE_GAUGE) convert_gauge(index, packed, host);
        else convert_spinor(index, packed, host);
#endif
    }

    void read(double *data) {
#ifdef BRIDGE_PACKED_FIELDS
        if (kind == BRIDGE_GAUGE) reverse_gauge(index, host, packed);
        else reverse_spinor(index, host, packed);
#endif
        std::copy_n(host.ptr(0), host.ntot(), data);
    }
};

namespace {
struct GaugeInput {
    const double *const *columns;
    const double *field_g;
    size_t bytes;
    const BridgeField *native;

    bool valid() const {
        if (native) return native->kind == BRIDGE_GAUGE;
        if (columns) return columns[0] && columns[1] && columns[2] && columns[3];
        return field_g && valid_size(BRIDGE_GAUGE, bytes);
    }
};

Parameters wilson_parameters(double kappa, const int *bc) {
    Parameters p;
    p.set_double("hopping_parameter", kappa);
#ifdef USE_ALT_ACCEL
    p.set_int("require_communication", 0);
#endif
    p.set_int_vector("boundary_condition", std::vector<int>(bc, bc + 4));
#ifdef USE_ALT_QXS
    p.set_string("gamma_matrix_type", "Dirac");
#else
    p.set_string("gamma_matrix_type", "Chiral");
#endif
    p.set_string("verbose_level", "Crucial");
    return p;
}
bool uses_basis(int method) {
    return method >= BRIDGE_GMRES && method <= BRIDGE_BICGSTAB_IDS_L;
}

#ifdef BRIDGE_PACKED_FIELDS
template<class F>
ASolver<F> *packed_solver(AFopr<F> *op, int method, int iterations, double tol) {
    using Real = typename F::real_t;
    const Real stop = Real(tol * tol);
    if (method == BRIDGE_CGNR) {
        auto *cg = new ASolver_CGNR<F>(op);
        cg->ASolver_CG<F>::set_parameters(iterations, stop);
        return cg;
    }
    if (method == BRIDGE_BICGSTAB_REAL) {
        auto *real = new ASolver_BiCGStab<F>(op);
        real->set_parameters(iterations, stop);
        return real;
    }
    auto *complex_solver = new ASolver_BiCGStab_Cmplx<F>(op);
    complex_solver->set_parameters(iterations, stop);
    return complex_solver;
}
#else
const char *const methods[] = {
    "BiCGStab_Cmplx", "CGNR", "CGNE", "GMRES_m_Cmplx", "BiCGStab_L_Cmplx",
    "BiCGStab_DS_L_Cmplx", "BiCGStab_IDS_L_Cmplx"
};
#endif
} // namespace

int bridge_solver_supported(int method, int precond, int inner) {
    if (state != State::active) return 0;
#ifdef BRIDGE_PACKED_FIELDS
    if (method == BRIDGE_FBICGSTAB && precond == BRIDGE_MIXED_PRECISION) {
#ifdef USE_ALT_QXS
        if (CommonParameters::Nsize(0) % VLENXS || CommonParameters::Nsize(1) % VLENYS)
            return 0;
#endif
        return inner == BRIDGE_BICGSTAB || inner == BRIDGE_CGNR;
    }
    return precond == BRIDGE_NONE && inner == 0 &&
           (method == BRIDGE_BICGSTAB || method == BRIDGE_BICGSTAB_REAL || method == BRIDGE_CGNR);
#else
    return precond == BRIDGE_NONE && inner == 0 && method >= 0 &&
           size_t(method) < sizeof(methods) / sizeof(methods[0]);
#endif
}

struct BridgeSolver {
    double tolerance;
    Field_G gauge;
    Field_F b, x;
    Wilson op;
#ifdef BRIDGE_PACKED_FIELDS
    NativeIndex index;
    NativeField packed_b, packed_x;
    std::unique_ptr<AFopr_Wilson<SingleField>> inner_op;
    std::unique_ptr<ASolver<SingleField>> inner_solver;
    std::unique_ptr<Mixed> preconditioner;
#endif
    std::unique_ptr<LinearSolver> solver;
    std::unique_ptr<NativeField> check;

    BridgeSolver(double kappa, const int *bc, int iterations, double tol,
                 const BridgeSolverOptions& opts)
        : tolerance(tol), gauge(CommonParameters::Nvol(), 4),
          op(wilson_parameters(kappa, bc)) {
        op.set_mode("D");
        // Normal-equation residuals need not equal the original Wilson residual.
        if (opts.method == BRIDGE_CGNR || opts.method == BRIDGE_CGNE) {
            check.reset(new NativeField);
            check->reset(24, b.nvol(), 1);
            tol = std::max(CommonParameters::epsilon_criterion(), 0.1 * tol);
        }
#ifdef BRIDGE_PACKED_FIELDS
        packed_b.reset(24, b.nvol(), 1);
        packed_x.reset(24, x.nvol(), 1);
        if (opts.preconditioner == BRIDGE_MIXED_PRECISION) {
            inner_op.reset(new AFopr_Wilson<SingleField>(wilson_parameters(kappa, bc)));
            inner_op->set_mode("D");
            inner_solver.reset(packed_solver<SingleField>(inner_op.get(), opts.inner_method,
                                 opts.inner_max_iterations, opts.inner_tolerance));
            preconditioner.reset(new Mixed(inner_solver.get()));
            auto *outer = new ASolver_FBiCGStab<NativeField>(&op, preconditioner.get());
            solver.reset(outer);
            outer->set_parameters(iterations, tol * tol, LinearSolver::ZERO);
        } else {
            solver.reset(packed_solver<NativeField>(&op, opts.method, iterations, tol));
        }
#else
        solver.reset(Solver::New(methods[opts.method], &op));
        if (!solver) throw std::runtime_error("Bridge++ solver registration failed");
        if (uses_basis(opts.method)) {
            Parameters p;
            p.set_int("maximum_number_of_iteration", iterations);
            p.set_int("maximum_number_of_restart", 1);
            p.set_double("convergence_criterion_squared", tol * tol);
            p.set_bool("use_initial_guess", false);
            p.set_double("Omega_tolerance", 0.7);
            p.set_int("number_of_orthonormal_vectors", opts.krylov_dim);
            p.set_double("tolerance_for_DynamicSelection_of_L", 0.1);
            p.set_string("verbose_level", "Crucial");
            solver->set_parameters(p);
        } else {
            solver->set_parameters(iterations, 1, tol * tol);
        }
#endif
    }

    void copy_columns(const double *const u[4]) {
        for (int mu = 0; mu < 4; ++mu)
            for (int site = 0; site < gauge.nvol(); ++site)
                for (int row = 0; row < 3; ++row)
                    for (int col = 0; col < 3; ++col) {
                        int i = 2 * (row + 3 * col + 9 * site);
                        gauge.set_ri(3 * row + col, site, mu, u[mu][i], u[mu][i+1]);
                    }
    }

    void set_gauge(GaugeInput input) {
        if (input.native) {
            std::copy_n(input.native->host.ptr(0), gauge.ntot(), gauge.ptr(0));
        } else if (input.field_g)
            std::copy_n(input.field_g, gauge.ntot(), gauge.ptr(0));
        else
            copy_columns(input.columns);
#ifdef BRIDGE_PACKED_FIELDS
        if (inner_op) inner_op->set_config(&gauge);
        if (input.native) {
            op.set_native(gauge, input.native->packed);
            return;
        }
#endif
        op.set_config(&gauge);
    }

#ifdef USE_ALT_QXS
    // The public spinors use Chiral components. QXS Wilson takes Dirac
    // components with an additional gamma_4 (see AFopr_Wilson::convert).
    // Their combined transform is its own inverse and permits in-place use.
    void rotate_spin(NativeField& dst, const NativeField& src) const {
        const double scale = 1.0 / std::sqrt(2.0);
#pragma omp parallel for
        for (int site = 0; site < src.nvol(); ++site)
            for (int c = 0; c < 3; ++c)
                for (int s = 0; s < 2; ++s)
                    for (int ri = 0; ri < 2; ++ri) {
                        int i = ri ? index.idx_SPi(c, s, site, 0) : index.idx_SPr(c, s, site, 0);
                        int j = ri ? index.idx_SPi(c, s+2, site, 0) : index.idx_SPr(c, s+2, site, 0);
                        double a = src.cmp(i), b = src.cmp(j);
                        dst.set(i, (a - b) * scale);
                        dst.set(j, -(a + b) * scale);
                    }
    }
#endif

    int run_native(NativeField& dst, const NativeField& src, double *residual, int *count) {
        const double norm_sq = residual ? src.norm2() : 0;
        if (residual && norm_sq == 0) {
            dst.set(0.0);
            *residual = 0;
            *count = 0;
            return BRIDGE_OK;
        }
#ifdef USE_ALT_QXS
        rotate_spin(packed_b, src);
        const NativeField& rhs = packed_b;
#else
        const NativeField& rhs = src;
#endif
#ifndef USE_ALT_ACCEL
#pragma omp parallel
#endif
        {
            if (residual) {
                // Negative input count requests a return on iteration exhaustion.
                int iterations = -1;
                double diff = 0;
                solver->solve(dst, rhs, iterations, diff);
                if (check) {
#pragma omp barrier
                    op.mult(*check, dst);
                    axpy(*check, -1.0, rhs);
                    diff = std::sqrt(check->norm2() / norm_sq);
                }
#pragma omp master
                {
                    *count = iterations;
                    *residual = diff;
                }
            } else {
                op.mult(dst, rhs);
            }
        }
#ifdef USE_ALT_QXS
        rotate_spin(dst, dst);
#endif
        if (residual && !(*residual <= tolerance)) return BRIDGE_NOT_CONVERGED;
        return BRIDGE_OK;
    }

    int run(double *out, const double *source, double *residual, int *count) {
        const size_t size = 24ULL * b.nvol();
        std::copy_n(source, size, b.ptr(0));
#ifdef BRIDGE_PACKED_FIELDS
        convert_spinor(index, packed_b, b);
        int status = run_native(packed_x, packed_b, residual, count);
        reverse_spinor(index, x, packed_x);
#else
        int status = run_native(x, b, residual, count);
#endif
        std::copy_n(x.ptr(0), size, out);
        return status;
    }
};

int bridge_abi_version(void) { return BRIDGE_ABI_VERSION; }

int bridge_init(const int *lattice, const int *grid) try {
    if (state != State::fresh) return BRIDGE_INVALID_STATE;
    int finalized, initialized, provided, ranks;
    MPI_Finalized(&finalized);
    if (finalized) return BRIDGE_INVALID_STATE;
    MPI_Initialized(&initialized);
    if (!initialized) {
        if (MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS)
            return BRIDGE_INTERNAL_ERROR;
        owns_mpi = true;
    } else {
        MPI_Query_thread(&provided);
    }
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    int remaining = ranks;
    // Field::ntot() and the padded Accel gauge indices use signed int.
    constexpr int max_sites = (INT_MAX / 72 / 32) * 32;
    int volume = 1;
    bool valid = lattice && grid;
    for (int d = 0; valid && d < 4; ++d) {
        valid = grid[d] > 0 && remaining % grid[d] == 0 && lattice[d] > 0
             && lattice[d] % grid[d] == 0
             && lattice[d] / grid[d] <= max_sites / volume;
        if (valid) {
            remaining /= grid[d];
            volume *= lattice[d] / grid[d];
        }
    }
#ifdef USE_ALT_QXS
    // Bridge++ exits on partial SIMD tiles. Reject them before setup.
    valid = valid && (lattice[0] / grid[0]) % VLENXD == 0
                  && (lattice[1] / grid[1]) % VLENYD == 0;
#endif
    if (!all_ranks(valid && remaining == 1)) return BRIDGE_INVALID_ARGUMENT;
    const int geometry[] = {lattice[0], lattice[1], lattice[2], lattice[3],
                            grid[0], grid[1], grid[2], grid[3]};
    if (!same_on_all_ranks(geometry, MPI_INT) || volume > INT_MAX / ranks)
        return BRIDGE_INVALID_ARGUMENT;
    int threads = provided >= MPI_THREAD_FUNNELED ? omp_get_max_threads() : 1;
#ifdef USE_ALT_ACCEL
    threads = 1;
    int devices = acc_get_num_devices(acc_device_nvidia);
    if (!all_ranks(devices > 0)) return BRIDGE_INTERNAL_ERROR;
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
    int local_rank;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_free(&local);
    acc_set_device_num(local_rank % devices, acc_device_nvidia);
#endif
    bridge_initialize(nullptr, nullptr);
    bridge_setup(std::vector<int>(lattice, lattice + 4), std::vector<int>(grid, grid + 4),
                 threads, 3, "stdout", "Crucial");
    state = State::active;
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_local_geometry(int *local, int *origin) {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!local || !origin) return BRIDGE_INVALID_ARGUMENT;
    for (int d = 0; d < 4; ++d) {
        local[d] = CommonParameters::Nsize(d);
        origin[d] = local[d] * Communicator::ipe(d);
    }
    return BRIDGE_OK;
}

static int create_solver(BridgeSolver **out, GaugeInput gauge, double kappa,
                         const int *bc, int iterations, double tol,
                         const BridgeSolverOptions& opts = {}) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    bool valid = out && gauge.valid() && bc && std::isfinite(kappa)
              && iterations > 0 && iterations <= (INT_MAX - 1) / 2
              && tol >= CommonParameters::epsilon_criterion() && tol < 1;
    for (int d = 0; valid && d < 4; ++d) valid = bc[d] == 1 || bc[d] == -1;
    valid = valid && bridge_solver_supported(opts.method, opts.preconditioner, opts.inner_method);
    if (opts.preconditioner == BRIDGE_MIXED_PRECISION)
        valid = valid && opts.inner_max_iterations > 0 && opts.inner_max_iterations <= (INT_MAX-1)/2
                      && opts.inner_tolerance >= 1e-7 && opts.inner_tolerance < 1;
    else
        valid = valid && opts.inner_max_iterations == 0 && opts.inner_tolerance == 0;
    if (uses_basis(opts.method))
        valid = valid && opts.krylov_dim > 0 && opts.krylov_dim < 46340
                      && iterations <= (INT_MAX-1) / (2 * opts.krylov_dim);
    else
        valid = valid && opts.krylov_dim == 0;
    if (!all_ranks(valid)) return BRIDGE_INVALID_ARGUMENT;
    // All C int settings are exactly representable in double.
    // A mismatched stopping rule can leave peers in different MPI collectives.
    const double config[] = {kappa, tol, double(iterations), double(bc[0]), double(bc[1]),
        double(bc[2]), double(bc[3]), double(opts.method), double(opts.preconditioner),
        double(opts.inner_method), double(opts.inner_max_iterations), opts.inner_tolerance,
        double(opts.krylov_dim)};
    if (!same_on_all_ranks(config, MPI_DOUBLE)) return BRIDGE_INVALID_ARGUMENT;
    std::unique_ptr<BridgeSolver> s(new BridgeSolver(kappa, bc, iterations, tol, opts));
    s->set_gauge(gauge);
    *out = s.release();
    ++live_solvers;
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

static int set_solver_gauge(BridgeSolver *s, GaugeInput u) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && u.valid())) return BRIDGE_INVALID_ARGUMENT;
    s->set_gauge(u);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solver_create(BridgeSolver **out, const double *const gauge[4],
                         double kappa, const int *bc, int iterations, double tol) {
    return create_solver(out, {gauge, nullptr, 0, nullptr}, kappa, bc, iterations, tol);
}

int bridge_solver_set_gauge(BridgeSolver *s, const double *const gauge[4]) {
    return set_solver_gauge(s, {gauge, nullptr, 0, nullptr});
}

int bridge_solver_create_field_g(BridgeSolver **out, const double *gauge,
                                 size_t bytes, double kappa, const int *bc,
                                 int iterations, double tol) {
    return create_solver(out, {nullptr, gauge, bytes, nullptr}, kappa, bc, iterations, tol);
}

int bridge_solver_set_gauge_field_g(BridgeSolver *s, const double *gauge, size_t bytes) {
    return set_solver_gauge(s, {nullptr, gauge, bytes, nullptr});
}

int bridge_apply(BridgeSolver *s, double *out, const double *b) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && out && b)) return BRIDGE_INVALID_ARGUMENT;
    return s->run(out, b, nullptr, nullptr);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solve(BridgeSolver *s, double *out, const double *b, double *res, int *n) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && out && b && res && n)) return BRIDGE_INVALID_ARGUMENT;
    return s->run(out, b, res, n);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_field_create(BridgeField **out, int kind, const double *data, size_t bytes) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(out && data && valid_size(kind, bytes))) return BRIDGE_INVALID_ARGUMENT;
    std::unique_ptr<BridgeField> field(new BridgeField(kind));
    field->write(data);
    *out = field.release();
    ++live_fields;
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_field_write(BridgeField *f, const double *data, size_t bytes) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(f && data && valid_size(f->kind, bytes))) return BRIDGE_INVALID_ARGUMENT;
    f->write(data);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_field_read(BridgeField *f, double *data, size_t bytes) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(f && data && valid_size(f->kind, bytes))) return BRIDGE_INVALID_ARGUMENT;
    f->read(data);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_field_destroy(BridgeField *f) {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!f) return BRIDGE_INVALID_ARGUMENT;
    delete f;
    --live_fields;
    return BRIDGE_OK;
}

int bridge_solver_create_native(BridgeSolver **out, const BridgeField *g,
                                double kappa, const int *bc, int iterations, double tol) {
    return create_solver(out, {nullptr, nullptr, 0, g}, kappa, bc, iterations, tol);
}

int bridge_solver_create_native_ex(BridgeSolver **out, const BridgeField *g,
                                   double kappa, const int *bc, int iterations, double tol,
                                   const BridgeSolverOptions *opts) {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(opts != nullptr)) return BRIDGE_INVALID_ARGUMENT;
    return create_solver(out, {nullptr, nullptr, 0, g}, kappa, bc, iterations, tol, *opts);
}

int bridge_solver_set_gauge_native(BridgeSolver *s, const BridgeField *g) {
    return set_solver_gauge(s, {nullptr, nullptr, 0, g});
}

static bool valid_spinors(BridgeField *x, const BridgeField *b) {
    return x && b && x != b && x->kind == BRIDGE_SPINOR && b->kind == BRIDGE_SPINOR;
}

int bridge_apply_native(BridgeSolver *s, BridgeField *x, const BridgeField *b) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && valid_spinors(x, b))) return BRIDGE_INVALID_ARGUMENT;
    return s->run_native(x->native(), b->native(), nullptr, nullptr);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solve_native(BridgeSolver *s, BridgeField *x, const BridgeField *b,
                        double *res, int *n) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(s && valid_spinors(x, b) && res && n)) return BRIDGE_INVALID_ARGUMENT;
    return s->run_native(x->native(), b->native(), res, n);
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_solver_destroy(BridgeSolver *s) {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!s) return BRIDGE_INVALID_ARGUMENT;
    delete s;
    --live_solvers;
    return BRIDGE_OK;
}

int bridge_shutdown() try {
    if (state == State::closed || live_solvers || live_fields) return BRIDGE_INVALID_STATE;
    if (state == State::active) bridge_finalize();
    else if (!owns_mpi) return BRIDGE_INVALID_STATE;
    if (owns_mpi) MPI_Finalize();
    state = State::closed;
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }
