/* omp_diag.c - Part A.2: loop over anti-diagonals d = i + j, omp for over one diagonal.
 *
 * Buffers are indexed by i:  d0[i] = H[i][d-i], d1 = diagonal d-1, d2 = diagonal d-2.
 *   H[i-1][j-1] -> d2[i-1]    H[i-1][j] -> d1[i-1]    H[i][j-1] -> d1[i]
 * Borders need no code: index 0 (row 0) is never written, and index i = d (column 0) has not
 * been written by any diagonal <= d, so both still hold the 0 from calloc. */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    int N = arg_int(argc, argv, 1, 0), M = arg_int(argc, argv, 2, 0), ID = arg_int(argc, argv, 3, 0);
    check_args(N, M, ID, "omp_diag N M ID   (threads: OMP_NUM_THREADS)");
    Params p = params_for_id(ID);
    char *A = make_seq(2 * p.seed, 1, N), *B = make_seq(2 * p.seed + 1, 1, M);
    int *b0 = (int *)xcalloc((size_t)N + 2, sizeof(int));
    int *b1 = (int *)xcalloc((size_t)N + 2, sizeof(int));
    int *b2 = (int *)xcalloc((size_t)N + 2, sizeof(int));
    Result res = result_init();

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        int *d0 = b0, *d1 = b1, *d2 = b2;         /* private pointers: every thread rotates its own */
        Result r = result_init();
        for (int d = 2; d <= N + M; d++) {
            int lo = imax(1, d - M), hi = imin(N, d - 1);
            #pragma omp for schedule(static)      /* implicit barrier ends the diagonal */
            for (int i = lo; i <= hi; i++) {
                int j = d - i;
                int v = d2[i - 1] + (A[i - 1] == B[j - 1] ? p.match : p.mismatch);
                v = imax(v, imax(d1[i - 1], d1[i]) + p.gap);
                v = imax(v, 0);
                d0[i] = v;
                r.sum += (uint32_t)v;
                /* cells are not visited in row-major order, so ties must be compared */
                if (v >= r.best && better(v, i, j, r.best, r.i, r.j)) { r.best = v; r.i = i; r.j = j; }
            }
            int *t = d2; d2 = d1; d1 = d0; d0 = t;
        }
        #pragma omp critical
        result_merge(&res, &r);
    }
    result_print(&res, omp_get_wtime() - t0);
    free(A); free(B); free(b0); free(b1); free(b2);
    return 0;
}
