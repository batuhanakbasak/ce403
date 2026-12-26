/* cuda_tiled.cu - Part C.2: one block per T x T tile, one launch per tile-diagonal.
 *
 * Thread t computes row t of the tile. In step s it is at column c = s - t, so all threads
 * together are on one anti-diagonal of the tile. The last three anti-diagonals are in shared
 * memory; __syncthreads() separates the steps. Global memory holds only tile borders:
 *   hrow[j] bottom border, vcol[i] right border, corner[tj] (same trick as omp_tiled.c). */
#include "cuda_common.h"

template <int T>
__global__ void tile_kernel(int d, int lo, int N, int M, const char *A, const char *B,
                            int *hrow, int *vcol, int *corner, Rows R, Params p) {
    __shared__ int dg[3][T];                                  /* dg[s%3][t] = value of thread t in step s */
    __shared__ int top[T + 1];                                /* top[0] = corner, top[c+1] = row above */
    int t = threadIdx.x;
    int ti = lo + blockIdx.x, tj = d - ti;
    int i0 = ti * T + 1, j0 = tj * T + 1;
    int h = min(T, N - i0 + 1), w = min(T, M - j0 + 1);
    int i = i0 + t;
    bool active = t < h;

    if (t < w) top[t + 1] = hrow[j0 + t];
    if (t == 0) top[0] = corner[tj];
    int left0 = active ? vcol[i] : 0;                         /* H[i][j0-1]   */
    int diag0 = (active && t > 0) ? vcol[i - 1] : 0;          /* H[i-1][j0-1] */
    __syncthreads();                                          /* borders read before anyone writes them */
    if (t == h - 1) corner[tj] = left0;

    int v = left0, best = -1, bj = 0; unsigned sum = 0;
    for (int s = 0; s < h + w - 1; s++) {
        int c = s - t;
        if (active && c >= 0 && c < w) {
            int up   = t == 0 ? top[c + 1] : dg[(s + 2) % 3][t - 1];
            int diag = t == 0 ? top[c] : (c == 0 ? diag0 : dg[(s + 1) % 3][t - 1]);
            int left = c == 0 ? left0 : dg[(s + 2) % 3][t];
            v = diag + (A[i] == B[j0 + c] ? p.match : p.mismatch);
            v = max(v, max(up, left) + p.gap);
            v = max(v, 0);
            dg[s % 3][t] = v;
            sum += (unsigned)v;
            if (v > best) { best = v; bj = j0 + c; }
            if (t == h - 1) hrow[j0 + c] = v;
        }
        __syncthreads();
    }
    if (active) {
        vcol[i] = v;                                          /* last column of the tile */
        R.sum[i] += sum;
        if (best > R.best[i]) { R.best[i] = best; R.j[i] = bj; }
    }
}

template <int T>
static void run(int N, int M, const char *A, const char *B, Rows R, Params p) {
    int nt = (N - 1) / T + 1, mt = (M - 1) / T + 1;
    int *hrow = dev_zeros<int>((size_t)M + 1), *vcol = dev_zeros<int>((size_t)N + 1), *corner = dev_zeros<int>(mt);
    GpuTimer tm; tm.start();
    for (int d = 0; d <= nt + mt - 2; d++) {
        int lo = imax(0, d - mt + 1), hi = imin(nt - 1, d);
        tile_kernel<T><<<hi - lo + 1, T>>>(d, lo, N, M, A, B, hrow, vcol, corner, R, p);
    }
    finish(N, R, tm);
}

int main(int argc, char **argv) {
    int N = arg_int(argc, argv, 1, 0), M = arg_int(argc, argv, 2, 0), ID = arg_int(argc, argv, 3, 0);
    int T = arg_int(argc, argv, 4, 128);
    check_args(N, M, ID, "cuda_tiled N M ID [T=128: 32 64 128 256 512]");
    Params p = params_for_id(ID);
    char *A = dev_seq(2 * p.seed, N), *B = dev_seq(2 * p.seed + 1, M);
    Rows R = dev_rows(N);
    switch (T) {                                              /* shared arrays need a compile-time size */
        case 32:  run<32>(N, M, A, B, R, p);  break;
        case 64:  run<64>(N, M, A, B, R, p);  break;
        case 128: run<128>(N, M, A, B, R, p); break;
        case 256: run<256>(N, M, A, B, R, p); break;
        case 512: run<512>(N, M, A, B, R, p); break;
        default: fprintf(stderr, "T must be 32, 64, 128, 256 or 512\n"); return 1;
    }
    return 0;
}
