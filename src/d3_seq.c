/* d3_seq.c - Part D3 baseline: the recurrence also uses H[i-1][j+1] + gap (when j < M). */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    int N = arg_int(argc, argv, 1, 0), M = arg_int(argc, argv, 2, 0), ID = arg_int(argc, argv, 3, 0);
    check_args(N, M, ID, "d3_seq N M ID");
    Params p = params_for_id(ID);
    char *A = make_seq(2 * p.seed, 1, N), *B = make_seq(2 * p.seed + 1, 1, M);
    /* column M+1 always stays 0; 0 + gap < 0 never wins against max(0,...), so no "j < M" test */
    int *prev = (int *)xcalloc((size_t)M + 2, sizeof(int));
    int *cur  = (int *)xcalloc((size_t)M + 2, sizeof(int));
    Result r = result_init();

    double t0 = omp_get_wtime();
    for (int i = 1; i <= N; i++) {
        const char a = A[i - 1];
        for (int j = 1; j <= M; j++) {
            int v = prev[j - 1] + (a == B[j - 1] ? p.match : p.mismatch);
            v = imax(v, imax(imax(prev[j], prev[j + 1]), cur[j - 1]) + p.gap);
            v = imax(v, 0);
            cur[j] = v;
            r.sum += (uint32_t)v;
            if (v > r.best) { r.best = v; r.i = i; r.j = j; }
        }
        int *t = prev; prev = cur; cur = t;
    }
    result_print(&r, omp_get_wtime() - t0);
    free(A); free(B); free(prev); free(cur);
    return 0;
}
