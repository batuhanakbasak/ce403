/* cuda_naive.cu - Part C.1: one kernel launch per anti-diagonal, one thread per cell.
 * Same index scheme as omp_diag.c; the three diagonals live in global memory. */
#include "cuda_common.h"

__global__ void diag_kernel(int d, int lo, int hi, const char *A, const char *B,
                            int *d0, const int *d1, const int *d2, Rows R, Params p) {
    int i = lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (i > hi) return;
    int j = d - i;
    int v = d2[i - 1] + (A[i] == B[j] ? p.match : p.mismatch);
    v = max(v, max(d1[i - 1], d1[i]) + p.gap);
    v = max(v, 0);
    d0[i] = v;
    row_update(R, i, v, j);
}

int main(int argc, char **argv) {
    int N = arg_int(argc, argv, 1, 0), M = arg_int(argc, argv, 2, 0), ID = arg_int(argc, argv, 3, 0);
    check_args(N, M, ID, "cuda_naive N M ID");
    Params p = params_for_id(ID);
    char *A = dev_seq(2 * p.seed, N), *B = dev_seq(2 * p.seed + 1, M);
    int *d0 = dev_zeros<int>((size_t)N + 2), *d1 = dev_zeros<int>((size_t)N + 2), *d2 = dev_zeros<int>((size_t)N + 2);
    Rows R = dev_rows(N);
    const int BS = 256;
    GpuTimer tm; tm.start();
    for (int d = 2; d <= N + M; d++) {                        /* N + M - 1 launches */
        int lo = imax(1, d - M), hi = imin(N, d - 1);
        diag_kernel<<<(hi - lo) / BS + 1, BS>>>(d, lo, hi, A, B, d0, d1, d2, R, p);
        int *t = d2; d2 = d1; d1 = d0; d0 = t;
    }
    finish(N, R, tm);
    return 0;
}
