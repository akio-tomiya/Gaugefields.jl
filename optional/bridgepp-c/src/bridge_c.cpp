#include "bridge_internal.hpp"
#include "ResourceManager/threadManager.h"

namespace {
enum class State { fresh, active, closed };
State state = State::fresh;
bool owns_mpi = false;
int live_handles = 0;
} // namespace

namespace bridge_internal {
bool active() { return state == State::active; }
void retain_handle() { ++live_handles; }
void release_handle() { --live_handles; }

bool all_ranks(bool valid) {
    int local = valid, global = 0;
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return global != 0;
}

} // namespace bridge_internal
using namespace bridge_internal;

struct BridgeGauge {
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

    BridgeGauge() : host(18, CommonParameters::Nvol(), 4) {
#ifdef BRIDGE_PACKED_FIELDS
        packed.reset(host.nin(), host.nvol(), host.nex());
#endif
    }

    void write(const double *data) {
        std::copy_n(data, host.ntot(), host.ptr(0));
#ifdef BRIDGE_PACKED_FIELDS
        convert_gauge(index, packed, host);
#endif
    }

    void read(double *data) {
#ifdef BRIDGE_PACKED_FIELDS
        reverse_gauge(index, host, packed);
#endif
        std::copy_n(host.ptr(0), host.ntot(), data);
    }
};

const Field& bridge_internal::gauge_host(const BridgeGauge& g) { return g.host; }
const NativeField& bridge_internal::gauge_native(const BridgeGauge& g) { return g.native(); }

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

int bridge_gauge_create(BridgeGauge **out, const double *data, size_t bytes) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(out && data && valid_gauge_size(bytes))) return BRIDGE_INVALID_ARGUMENT;
    std::unique_ptr<BridgeGauge> field(new BridgeGauge());
    field->write(data);
    *out = field.release();
    retain_handle();
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_gauge_write(BridgeGauge *f, const double *data, size_t bytes) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(f && data && valid_gauge_size(bytes))) return BRIDGE_INVALID_ARGUMENT;
    f->write(data);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_gauge_read(BridgeGauge *f, double *data, size_t bytes) try {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!all_ranks(f && data && valid_gauge_size(bytes))) return BRIDGE_INVALID_ARGUMENT;
    f->read(data);
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }

int bridge_gauge_destroy(BridgeGauge *f) {
    if (state != State::active) return BRIDGE_INVALID_STATE;
    if (!f) return BRIDGE_INVALID_ARGUMENT;
    delete f;
    release_handle();
    return BRIDGE_OK;
}

int bridge_shutdown() try {
    if (state == State::closed || live_handles) return BRIDGE_INVALID_STATE;
    // Upstream bridge_finalize also finalizes MPI. Preserve an external owner.
    if (state == State::active) {
        if (owns_mpi) bridge_finalize();
        else ThreadManager::finalize();
    }
    else if (!owns_mpi) return BRIDGE_INVALID_STATE;
    else MPI_Finalize();
    state = State::closed;
    return BRIDGE_OK;
} catch (...) { return BRIDGE_INTERNAL_ERROR; }
