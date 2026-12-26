/* cuda_opt.cu - Part C.3: optimized tiled kernel. Changes compared with cuda_tiled.cu:
 *  1. Rectangular tiles, T rows x W = K*T columns. A tile takes T+W-1 steps for T*W cells, so the
 *     average share of busy threads is W/(T+W-1): about 50 % for K = 1 and 80 % for K = 4.
 *     There are also fewer launches: N/T + M/W - 1.
 *  2. Registers instead of shared memory: "left" is the thread's own previous value and "diag" is
 *     the previous "up". Only one value per thread and step goes through shared memory.
 *  3. The top border and the tile's part of B are read into shared memory with coalesced loads;
 *     the bottom border is built in the same array and written back with coalesced stores.
 * K = 1 isolates the effect of 2 and 3. */
#include "cuda_common.h"

template <int T, int W>
__global__ void opt_kernel(int d, int lo, int N, int M, const char *A, const char *B,
                           int *hrow, int *vcol, int *corner, Rows R, Params p) {
    __shared__ int  edge[W];                                  /* in: row above, out: bottom row */
    __shared__ char bs[W];
    __shared__ int  pass[2][T];                               /* value handed to the thread below */
    int t = threadIdx.x;
    int ti = lo + blockIdx.x, tj = d - ti;
    int i0 = ti * T + 1, j0 = tj * W + 1;
    int h = min(T, N - i0 + 1), w = min(W, M - j0 + 1);
    int i = i0 + t;
    bool active = t < h;

    for (int c = t; c < w; c += T) { edge[c] = hrow[j0 + c]; bs[c] = B[j0 + c]; }
    int left = active ? vcol[i] : 0;
    int diag = t == 0 ? corner[tj] : (active ? vcol[i - 1] : 0);
    char a = active ? A[i] : 0;
    __syncthreads();
    if (t == h - 1) corner[tj] = left;

    int best = -1, bj = 0; unsigned sum = 0;
    for (int s = 0; s < h + w - 1; s++) {
        int c = s - t;
        if (active && c >= 0 && c < w) {
            int up = t == 0 ? edge[c] : pass[(s + 1) & 1][t - 1];
            int v = diag + (a == bs[c] ? p.match : p.mismatch);
            v = max(v, max(up, left) + p.gap);
            v = max(v, 0);
            diag = up; left = v;
            if (t == h - 1) edge[c] = v; else pass[s & 1][t] = v;
            sum += (unsigned)v;
            if (v > best) { best = v; bj = j0 + c; }
        }
        __syncthreads();
    }
    for (int c = t; c < w; c += T) hrow[j0 + c] = edge[c];
    if (active) {
        vcol[i] = left;
        R.sum[i] += sum;
        if (best > R.best[i]) { R.best[i] = best; R.j[i] = bj; }
    }
}

template <int T, int W>
static void run(int N, int M, const char *A, const char *B, Rows R, Params p) {
    int nt = (N - 1) / T + 1, mt = (M - 1) / W + 1;
    int *hrow = dev_zeros<int>((size_t)M + 1), *vcol = dev_zeros<int>((size_t)N + 1), *corner = dev_zeros<int>(mt);
    GpuTimer tm; tm.start();
    for (int d = 0; d <= nt + mt - 2; d++) {
        int lo = imax(0, d - mt + 1), hi = imin(nt - 1, d);
        opt_kernel<T, W><<<hi - lo + 1, T>>>(d, lo, N, M, A, B, hrow, vcol, corner, R, p);
    }
    finish(N, R, tm);
}
template <int T>
static int run_k(int K, int N, int M, const char *A, const char *B, Rows R, Params p) {
    switch (K) {
        case 1: run<T, T>(N, M, A, B, R, p);     return 0;
        case 2: run<T, 2 * T>(N, M, A, B, R, p); return 0;
        case 4: run<T, 4 * T>(N, M, A, B, R, p); return 0;
        case 8: run<T, 8 * T>(N, M, A, B, R, p); return 0;
    }
    fprintf(stderr, "K must be 1, 2, 4 or 8\n"); return 1;
}

int main(int argc, char **argv) {
    int N = arg_int(argc, argv, 1, 0), M = arg_int(argc, argv, 2, 0), ID = arg_int(argc, argv, 3, 0);
    int T = arg_int(argc, argv, 4, 128), K = arg_int(argc, argv, 5, 4);
    check_args(N, M, ID, "cuda_opt N M ID [T=128: 32 64 128 256 512] [K=4: 1 2 4 8]");
    Params p = params_for_id(ID);
    char *A = dev_seq(2 * p.seed, N), *B = dev_seq(2 * p.seed + 1, M);
    Rows R = dev_rows(N);
    switch (T) {
        case 32:  return run_k<32>(K, N, M, A, B, R, p);
        case 64:  return run_k<64>(K, N, M, A, B, R, p);
        case 128: return run_k<128>(K, N, M, A, B, R, p);
        case 256: return run_k<256>(K, N, M, A, B, R, p);
        case 512: return run_k<512>(K, N, M, A, B, R, p);
    }
    fprintf(stderr, "T must be 32, 64, 128, 256 or 512\n");
    return 1;
}
