/* omp_tiled.c - Part A.3: wavefront over T x T tiles; each tile is computed by one thread.
 *
 * Memory: row[M] (bottom borders), col[N] (right borders), corner[one per tile column].
 * corner[tj] = H above-left of the next tile in tile column tj. The left border that tile
 * (ti,tj) reads ends with H[i1][j0-1], which is the corner of tile (ti+1,tj): save it
 * before sw_block overwrites col[]. */
#include <omp.h>
#include "block.h"

int main(int argc, char **argv) {
    int N = arg_int(argc, argv, 1, 0), M = arg_int(argc, argv, 2, 0), ID = arg_int(argc, argv, 3, 0);
    int T = arg_int(argc, argv, 4, 512);
    check_args(N, M, ID, "omp_tiled N M ID [T=512]   (threads: OMP_NUM_THREADS)");
    if (T < 1) T = 512;
    Params p = params_for_id(ID);
    char *A = make_seq(2 * p.seed, 1, N), *B = make_seq(2 * p.seed + 1, 1, M);
    int nt = (N - 1) / T + 1, mt = (M - 1) / T + 1;   /* number of tile rows / columns */
    int *row = (int *)xcalloc((size_t)M, sizeof(int));
    int *col = (int *)xcalloc((size_t)N, sizeof(int));
    int *corner = (int *)xcalloc((size_t)mt, sizeof(int));
    Result res = result_init();

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        Result r = result_init();
        for (int d = 0; d <= nt + mt - 2; d++) {
            int lo = imax(0, d - mt + 1), hi = imin(nt - 1, d);
            #pragma omp for schedule(dynamic, 1)
            for (int ti = lo; ti <= hi; ti++) {
                int tj = d - ti;
                int i0 = ti * T, j0 = tj * T;     /* 0-based */
                int h = imin(T, N - i0), w = imin(T, M - j0);
                int c = corner[tj];
                corner[tj] = col[i0 + h - 1];
                sw_block(A + i0, B + j0, h, w, row + j0, col + i0, c, i0 + 1, j0 + 1, p, &r);
            }
        }
        #pragma omp critical
        result_merge(&res, &r);
    }
    result_print(&res, omp_get_wtime() - t0);
    free(A); free(B); free(row); free(col); free(corner);
    return 0;
}
