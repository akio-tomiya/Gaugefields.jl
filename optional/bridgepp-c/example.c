#include "bridge_c.h"
#include <stdio.h>

/* A point source on a 4^4 unit gauge configuration, one MPI rank. */
int main(void) {
    enum { V = 4*4*4*4 };
    const int lattice[4] = {4,4,4,4}, grid[4] = {1,1,1,1}, bc[4] = {1,1,1,-1};
    static double links[4][18*V], source[24*V], solution[24*V];
    const double *u[4] = {links[0], links[1], links[2], links[3]};
    for (int mu = 0; mu < 4; ++mu)
        for (int site = 0; site < V; ++site)
            for (int c = 0; c < 3; ++c)
                links[mu][18*site + 2*(c + 3*c)] = 1.0;
    source[0] = 1.0;

    BridgeSolver *solver = NULL;
    int status = bridge_init(lattice, grid);
    if (!status) status = bridge_solver_create(&solver, u, 0.10, bc, 500, 1e-12);
    if (!status) {
        double residual;
        int nconv;
        status = bridge_solve(solver, solution, source, &residual, &nconv);
        if (!status)
            printf("x[0] = %.15g, relative residual = %.3e, nconv = %d\n",
                   solution[0], residual, nconv);
        bridge_solver_destroy(solver);
    }
    bridge_shutdown();
    if (status) fprintf(stderr, "Bridge error %d\n", status);
    return status;
}
