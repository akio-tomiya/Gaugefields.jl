#ifndef BRIDGE_C_H
#define BRIDGE_C_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BridgeGauge BridgeGauge;

enum BridgeStatus {
    BRIDGE_OK = 0,
    BRIDGE_INVALID_ARGUMENT = 1,
    BRIDGE_INVALID_STATE = 2,
    BRIDGE_INTERNAL_ERROR = 4
};

/* This local query is safe before MPI or Bridge++ initialization. */
#define BRIDGE_ABI_VERSION 2
int bridge_abi_version(void);

/* Call once per process. All operations use MPI_COMM_WORLD in matching order.
   Axes are x,y,z,t. The product of grid[] must equal the number of ranks.
   QXS requires local sizes divisible by 4 in x and 2 in y. */
int bridge_init(const int lattice_size[4], const int grid[4]);
int bridge_local_geometry(int local_size[4], int origin[4]);

/* One contiguous host buffer in standard Bridge++ Field_G order.
   Re U(row,col) at 2*(col + 3*row + 9*(site + local_volume*mu)), Im at +1.
   gauge_bytes must equal 72*local_volume*sizeof(double). No halos.
   These calls copy the buffer without transposing it. */
int bridge_gauge_create(BridgeGauge **out, const double *data, size_t bytes);
int bridge_gauge_write(BridgeGauge *gauge, const double *data, size_t bytes);
int bridge_gauge_read(BridgeGauge *gauge, double *data, size_t bytes);
int bridge_gauge_destroy(BridgeGauge *gauge);
int bridge_shutdown(void);

#ifdef __cplusplus
}
#endif
#endif
