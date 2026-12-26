/* d3_cuda.cu - Part D3 on the GPU. See d3_omp.c for the schedule.
 * mode 0: one launch per wave t = 2i + j.
 * mode 1: T x W tiles in sheared coordinates (i, c = i + j), one launch per tile-diagonal. */
#include "cuda_common.h"

__global__ void wave_kernel(int t, int lo, int hi, int M, const char *A, const char *B,
                            int *w0, const int *w1, const int *w2, const int *w3, Rows R, Params p) {
    int i = lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (i > hi) return;
    int j = t - 2 * i;
    int v = w3[i - 1] + (A[i] == B[j] ? p.match : p.mismatch);
    int g = max(w1[i], w2[i - 1]);                            /* left, up */
    if (j < M) g = max(g, w1[i - 1]);                         /* up-right */
    v = max(max(v, g + p.gap), 0);
    w0[i] = v;
    row_update(R, i, v, j);
}

/* Thread k handles row i = i0+k. In step s it is at c = c0 + s - k. The thread above was at the
 * same c one step earlier, so its value is H(i-1,c) = up-right. Shifting it through registers
 * gives H(i-1,c-1) = up and H(i-1,c-2) = diag. Cells with j < 1 or j > M are simply 0. */
template <int T, int W>
__global__ void skew_kernel(int d, int lo, int N, int M, const char *A, const char *B, int *hrow,
                            int *v1, int *v2, int *k1, int *k2, Rows R, Params p) {
    __shared__ int edge[W];
    __shared__ int pass[2][T];
    int k = threadIdx.x;
    int ti = lo + blockIdx.x, tc = d - ti;
    int i0 = ti * T + 1, c0 = tc * W;
    int h = min(T, N - i0 + 1);
    int i = i0 + k;
    bool active = k < h;

    for (int c = k; c < W; c += T) edge[c] = hrow[c0 + c];
    int o1 = active ? v1[i] : 0, o2 = active ? v2[i] : 0;
    int x1 = k == 0 ? k1[tc] : (active ? v1[i - 1] : 0);
    int x2 = k == 0 ? k2[tc] : (active ? v2[i - 1] : 0);
    char a = active ? A[i] : 0;
    __syncthreads();
    if (k == h - 1) { k1[tc] = o1; k2[tc] = o2; }

    int left = o1, left2 = o2, best = -1, bj = 0; unsigned sum = 0;
    for (int s = 0; s < h + W - 1; s++) {
        int c = s - k;
        if (active && c >= 0 && c < W) {
            int x0 = k == 0 ? edge[c] : pass[(s + 1) & 1][k - 1];
            int j = c0 + c - i, v = 0;
            if (j >= 1 && j <= M) {
                v = x2 + (a == B[j] ? p.match : p.mismatch);
                v = max(v, max(max(x0, x1), left) + p.gap);
                v = max(v, 0);
                sum += (unsigned)v;
                if (v > best) { best = v; bj = j; }
            }
            x2 = x1; x1 = x0; left2 = left; left = v;
            if (k == h - 1) edge[c] = v; else pass[s & 1][k] = v;
        }
        __syncthreads();
    }
    for (int c = k; c < W; c += T) hrow[c0 + c] = edge[c];
    if (active) {
        v1[i] = left; v2[i] = left2;
        R.sum[i] += sum;
        if (best > R.best[i]) { R.best[i] = best; R.j[i] = bj; }
    }
}

static void run_wave(int N, int M, const char *A, const char *B, Rows R, Params p) {
    int *w[4];
    for (int k = 0; k < 4; k++) w[k] = dev_zeros<int>((size_t)N + 2);
    const int BS = 256;
    GpuTimer tm; tm.start();
    for (int t = 3; t <= 2 * N + M; t++) {
        int lo = t - M <= 2 ? 1 : (t - M + 1) / 2, hi = imin(N, (t - 1) / 2);
        if (lo <= hi)
            wave_kernel<<<(hi - lo) / BS + 1, BS>>>(t, lo, hi, M, A, B, w[0], w[1], w[2], w[3], R, p);
        int *x = w[3]; w[3] = w[2]; w[2] = w[1]; w[1] = w[0]; w[0] = x;
    }
    finish(N, R, tm);
}

template <int T, int W>
static void run_tiled(int N, int M, const char *A, const char *B, Rows R, Params p) {
    int nt = (N - 1) / T + 1, ct = (N + M + 2) / W + 1;
    int *hrow = dev_zeros<int>((size_t)ct * W);
    int *v1 = dev_zeros<int>((size_t)N + 1), *v2 = dev_zeros<int>((size_t)N + 1);
    int *k1 = dev_zeros<int>(ct), *k2 = dev_zeros<int>(ct);
    GpuTimer tm; tm.start();
    for (int d = 0; d <= nt + ct - 2; d++) {
        int lo = imax(0, d - ct + 1), hi = imin(nt - 1, d);
        /* skip tiles outside the parallelogram (same test as d3_omp.c); the rest is contiguous */
        while (lo <= hi && (d - lo) * W > imin(N, (lo + 1) * T) + M + 2) lo++;
        while (lo <= hi && (d - hi) * W + W - 1 < hi * T + 2) hi--;
        if (lo > hi) continue;
        skew_kernel<T, W><<<hi - lo + 1, T>>>(d, lo, N, M, A, B, hrow, v1, v2, k1, k2, R, p);
    }
    finish(N, R, tm);
}

int main(int argc, char **argv) {
    int N = arg_int(argc, argv, 1, 0), M = arg_int(argc, argv, 2, 0), ID = arg_int(argc, argv, 3, 0);
    int mode = arg_int(argc, argv, 4, 1), T = arg_int(argc, argv, 5, 128);
    check_args(N, M, ID, "d3_cuda N M ID [mode: 0=wave 1=tiled] [T=128: 32 64 128 256] (W = 4T)");
    Params p = params_for_id(ID);
    char *A = dev_seq(2 * p.seed, N), *B = dev_seq(2 * p.seed + 1, M);
    Rows R = dev_rows(N);
    if (mode == 0) { run_wave(N, M, A, B, R, p); return 0; }
    switch (T) {
        case 32:  run_tiled<32, 128>(N, M, A, B, R, p);   break;
        case 64:  run_tiled<64, 256>(N, M, A, B, R, p);   break;
        case 128: run_tiled<128, 512>(N, M, A, B, R, p);  break;
        case 256: run_tiled<256, 1024>(N, M, A, B, R, p); break;
        default: fprintf(stderr, "T must be 32, 64, 128 or 256\n"); return 1;
    }
    return 0;
}
