#pragma once
// Private to wrapper sources compiled into the same shared object.
// Keep all Bridge++ types and pointers out of the public C headers.
#include "bridge_c.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>
#include <mpi.h>
#include <omp.h>
#include "Field/field_G.h"
#include "bridge_setup.h"
#undef Nc
#ifdef USE_ALT_QXS
#include "lib_alt_QXS/Field/afield.h"
#include "lib_alt_QXS/Field/afield-inc.h"
#include "lib_alt_QXS/Field/aindex_lex.h"
using NativeField = AField<double, QXS>;
#elif defined(USE_ALT_ACCEL)
#include <openacc.h>
#include "lib_alt_Accel/Field/afield.h"
#include "lib_alt_Accel/Field/afield-inc.h"
using NativeField = AField<double, ACCEL>;
#endif

#if defined(USE_ALT_QXS) || defined(USE_ALT_ACCEL)
#define BRIDGE_PACKED_FIELDS
using NativeIndex = AIndex_lex<double, NativeField::IMPL>;
#else
using NativeField = Field;
#endif

namespace bridge_internal {
bool active();
void retain_handle();
void release_handle();
bool all_ranks(bool valid);

template<class T, size_t N>
bool same_on_all_ranks(const T (&values)[N], MPI_Datatype type) {
    T root[N];
    std::copy_n(values, N, root);
    MPI_Bcast(root, N, type, 0, MPI_COMM_WORLD);
    return all_ranks(std::equal(values, values + N, root));
}

inline bool valid_gauge_size(size_t bytes) {
    return bytes == 72 * sizeof(double) * CommonParameters::Nvol();
}

// Read-only views are valid until the next write or destruction.
const Field& gauge_host(const BridgeGauge& gauge);
const NativeField& gauge_native(const BridgeGauge& gauge);
} // namespace bridge_internal
