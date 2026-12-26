/* brute.c - reference with the FULL table (small sizes only!). brute N M ID [d3=0|1] */
#include "../src/common.h"
int main(int argc, char **argv) {
    int N = arg_int(argc, argv, 1, 0), M = arg_int(argc, argv, 2, 0), ID = arg_int(argc, argv, 3, 0);
    int d3 = arg_int(argc, argv, 4, 0);
    check_args(N, M, ID, "brute N M ID [d3]");
    Params p = params_for_id(ID);
    size_t W = (size_t)M + 1;
    int *H = (int *)xcalloc(((size_t)N + 1) * W, sizeof(int));
    Result r = result_init();
#define AT(i, j) H[(size_t)(i) * W + (size_t)(j)]
    for (int i = 1; i <= N; i++) for (int j = 1; j <= M; j++) {
        int s = seq_char(2 * p.seed, i) == seq_char(2 * p.seed + 1, j) ? p.match : p.mismatch;
        int v = imax(0, AT(i-1, j-1) + s);
        v = imax(v, AT(i-1, j) + p.gap);
        v = imax(v, AT(i, j-1) + p.gap);
        if (d3 && j < M) v = imax(v, AT(i-1, j+1) + p.gap);
        AT(i, j) = v; r.sum += (uint32_t)v;
        if (v > r.best) { r.best = v; r.i = i; r.j = j; }
    }
    result_print(&r, 0.0);
    free(H); return 0;
}
