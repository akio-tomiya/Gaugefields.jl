#include "bridge_c.h"
#include <stdio.h>
#include <string.h>
#ifdef EXTERNAL_MPI
#include <mpi.h>
#endif

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "Failed: %s\n", #expr); return 1; } } while (0)

int main(void) {
    int rank = 0, grid[4] = {1, 1, 1, 1};
#ifdef EXTERNAL_MPI
    MPI_Init(NULL, NULL);
    MPI_Comm_size(MPI_COMM_WORLD, grid + 3);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    const int lattice[4] = {4, 4, 4, 4 * grid[3]};
    static double links[72 * 4*4*4*4], restored[72 * 4*4*4*4];
    BridgeGauge *g = NULL;
    CHECK(bridge_abi_version() == BRIDGE_ABI_VERSION);
    CHECK(bridge_init(lattice, grid) == BRIDGE_OK);
    for (size_t i = 0; i < sizeof links / sizeof *links; ++i)
        links[i] = i + rank * 0.5;
    CHECK(bridge_gauge_create(&g, links, sizeof links - 1) == BRIDGE_INVALID_ARGUMENT);
    CHECK(bridge_gauge_create(&g, links, sizeof links) == BRIDGE_OK);
    CHECK(bridge_shutdown() == BRIDGE_INVALID_STATE);
    CHECK(bridge_gauge_read(g, restored, sizeof restored) == BRIDGE_OK);
    CHECK(memcmp(links, restored, sizeof links) == 0);
    links[1] = -3.0;
    CHECK(bridge_gauge_write(g, links, sizeof links) == BRIDGE_OK);
    CHECK(bridge_gauge_read(g, restored, sizeof restored) == BRIDGE_OK);
    CHECK(memcmp(links, restored, sizeof links) == 0);
    CHECK(bridge_gauge_destroy(g) == BRIDGE_OK);
    CHECK(bridge_shutdown() == BRIDGE_OK);
#ifdef EXTERNAL_MPI
    MPI_Finalize();
#endif
    puts("Gauge round trip passed");
    return 0;
}
