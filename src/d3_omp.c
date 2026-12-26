/* d3_omp.c - Part D3 with OpenMP.
 *
 * Cell (i,j) needs (i,j-1), (i-1,j-1), (i-1,j) and now (i-1,j+1). The last one lies on the SAME
 * anti-diagonal i+j, so the old schedule is invalid. With t = 2i + j the four dependencies lie on
 * waves t-1, t-3, t-2, t-1: all earlier. Cells with equal 2i+j can run in parallel.
 *
 * mode 0 (wave):  one omp for per wave t, four buffers indexed by i.
 * mode 1 (tiled): shear the table with c = i + j. The dependencies become (0,-1), (-1,-2), (-1,-1),
 *                 (-1,0) in (i,c): never "to the right", so rectangular tiles in (i,c) are legal
 *                 and the ordinary tile wavefront ti + tc works again. */
#include <omp.h>
#include "common.h"

static Result run_wave(const char *A, const char *B, int N, int M, Params p) {
    int *b[4];
    for (int k = 0; k < 4; k++) b[k] = (int *)xcalloc((size_t)N + 2, sizeof(int));
    Result res = result_init();
    #pragma omp parallel
    {
        int *w0 = b[0], *w1 = b[1], *w2 = b[2], *w3 = b[3];
        Result r = result_init();
        for (int t = 3; t <= 2 * N + M; t++) {
            int lo = t - M <= 2 ? 1 : (t - M + 1) / 2;        /* j <= M */
            int hi = imin(N, (t - 1) / 2);                    /* j >= 1 */
            #pragma omp for schedule(static)
            for (int i = lo; i <= hi; i++) {
                int j = t - 2 * i;
                int v = w3[i - 1] + (A[i - 1] == B[j - 1] ? p.match : p.mismatch);
                int g = imax(w1[i], w2[i - 1]);               /* left, up */
                if (j < M) g = imax(g, w1[i - 1]);            /* up-right */
                v = imax(imax(v, g + p.gap), 0);
                w0[i] = v;
                r.sum += (uint32_t)v;
                if (v >= r.best && better(v, i, j, r.best, r.i, r.j)) { r.best = v; r.i = i; r.j = j; }
            }
            int *x = w3; w3 = w2; w2 = w1; w1 = w0; w0 = x;
        }
        #pragma omp critical
        result_merge(&res, &r);
    }
    for (int k = 0; k < 4; k++) free(b[k]);
    return res;
}

/* One tile in sheared coordinates: rows i0..i1, sheared columns c0..c1 (all inclusive, 1-based i).
 * row[c] = H(i-1,c) of the row above; v1[i], v2[i] = H(i,c0-1), H(i,c0-2);
 * k1, k2 = the same two values for row i0-1. */
static void skew_tile(const char *A, const char *B, int M, int i0, int i1, int c0, int c1,
                      int *row, int *v1, int *v2, int k1, int k2, Params p, Result *res) {
    int best = -1, bi = 0, bj = 0;
    uint32_t sum = 0;
    for (int i = i0; i <= i1; i++) {
        int o1 = v1[i], o2 = v2[i];                           /* old left border of this row */
        int lo = imax(c0, i + 1), hi = imin(c1, i + M);       /* valid cells: 1 <= c-i <= M */
        if (lo <= hi) {
            int left = lo == c0 ? o1 : 0;                                   /* H(i,  c-1) */
            int x1 = lo - 1 >= c0 ? row[lo - 1] : k1;                       /* H(i-1,c-1) = up   */
            int x2 = lo - 2 >= c0 ? row[lo - 2] : (lo - 2 == c0 - 1 ? k1 : k2); /* H(i-1,c-2) = diag */
            const char a = A[i - 1];
            for (int c = lo; c <= hi; c++) {
                int x0 = row[c];                                            /* H(i-1,c)   = up-right */
                int v = x2 + (a == B[c - i - 1] ? p.match : p.mismatch);
                v = imax(v, imax(imax(x0, x1), left) + p.gap);
                v = imax(v, 0);
                sum += (uint32_t)v;
                if (v > best) { best = v; bi = i; bj = c - i; }
                row[c] = v;
                x2 = x1; x1 = x0; left = v;
            }
        }
        if (c0 <= i && i <= c1) row[i] = 0;                   /* column j = 0 */
        v1[i] = row[c1]; v2[i] = row[c1 - 1];
        k1 = o1; k2 = o2;
    }
    if (best >= 0) { Result r = { best, bi, bj, sum }; result_merge(res, &r); }
}

static Result run_tiled(const char *A, const char *B, int N, int M, int T, Params p) {
    int nt = (N - 1) / T + 1;
    int ct = (N + M + 2) / T + 1;                             /* tile tc covers c = tc*T .. tc*T+T-1 */
    int *row = (int *)xcalloc((size_t)ct * T, sizeof(int));
    int *v1 = (int *)xcalloc((size_t)N + 1, sizeof(int)), *v2 = (int *)xcalloc((size_t)N + 1, sizeof(int));
    int *k1 = (int *)xcalloc((size_t)ct, sizeof(int)), *k2 = (int *)xcalloc((size_t)ct, sizeof(int));
    Result res = result_init();
    #pragma omp parallel
    {
        Result r = result_init();
        for (int d = 0; d <= nt + ct - 2; d++) {
            int lo = imax(0, d - ct + 1), hi = imin(nt - 1, d);
            #pragma omp for schedule(dynamic, 1)
            for (int ti = lo; ti <= hi; ti++) {
                int tc = d - ti;
                int i0 = ti * T + 1, i1 = imin(N, i0 + T - 1), c0 = tc * T, c1 = c0 + T - 1;
                /* skip tiles outside the parallelogram; +2 keeps the two corner values correct */
                if (c1 < i0 + 1 || c0 > i1 + M + 2) continue;
                int a1 = k1[tc], a2 = k2[tc];
                k1[tc] = v1[i1]; k2[tc] = v2[i1];
                skew_tile(A, B, M, i0, i1, c0, c1, row, v1, v2, a1, a2, p, &r);
            }
        }
        #pragma omp critical
        result_merge(&res, &r);
    }
    free(row); free(v1); free(v2); free(k1); free(k2);
    return res;
}

int main(int argc, char **argv) {
    int N = arg_int(argc, argv, 1, 0), M = arg_int(argc, argv, 2, 0), ID = arg_int(argc, argv, 3, 0);
    int mode = arg_int(argc, argv, 4, 1), T = arg_int(argc, argv, 5, 512);
    check_args(N, M, ID, "d3_omp N M ID [mode: 0=wave 1=tiled] [T=512]");
    if (T < 2) T = 2;                                         /* a tile must hold two border columns */
    Params p = params_for_id(ID);
    char *A = make_seq(2 * p.seed, 1, N), *B = make_seq(2 * p.seed + 1, 1, M);
    double t0 = omp_get_wtime();
    Result r = mode == 0 ? run_wave(A, B, N, M, p) : run_tiled(A, B, N, M, T, p);
    result_print(&r, omp_get_wtime() - t0);
    free(A); free(B);
    return 0;
}
