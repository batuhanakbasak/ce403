/* cuda_common.h - device setup and the final reduction, shared by all CUDA versions.
 *
 * Every kernel keeps one record per table row: rsum[i], rbest[i], rj[i]. In one launch no two
 * threads work on the same row, and a row is always processed from left to right. Therefore
 *   - no atomics are needed while the table is filled, and
 *   - a strict ">" keeps the smallest j of each row.
 * reduce_rows() then combines the N records on the GPU. */
#ifndef CUDA_COMMON_H
#define CUDA_COMMON_H
#include <cuda_runtime.h>
#include "common.h"

#define CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

typedef unsigned long long u64;

struct Rows { unsigned *sum; int *best; int *j; };            /* index 1..N */

static size_t g_dev_bytes = 0;                                /* device bytes allocated by dev_zeros */
template <class X> static X *dev_zeros(size_t n) {
    g_dev_bytes += n * sizeof(X);
    X *p; CHECK(cudaMalloc((void **)&p, n * sizeof(X))); CHECK(cudaMemset(p, 0, n * sizeof(X))); return p;
}
static char *dev_seq(uint32_t sid, int n) {                   /* 1-based on the device */
    char *h = make_seq(sid, 0, n + 1), *d = dev_zeros<char>((size_t)n + 1);
    CHECK(cudaMemcpy(d, h, (size_t)n + 1, cudaMemcpyHostToDevice)); free(h); return d;
}
static Rows dev_rows(int N) {
    Rows r = { dev_zeros<unsigned>((size_t)N + 1), dev_zeros<int>((size_t)N + 1), dev_zeros<int>((size_t)N + 1) };
    return r;
}

__device__ static inline void row_update(Rows R, int i, int v, int j) {
    R.sum[i] += (unsigned)v;
    if (v > R.best[i]) { R.best[i] = v; R.j[i] = j; }
}

#define RB 256
/* key = (score << 32) | (0xFFFFFFFF - i): the maximum key is the best score with the smallest i. */
__global__ void reduce_rows(int N, Rows R, unsigned *gsum, u64 *gkey) {
    __shared__ unsigned s[RB];
    __shared__ u64 k[RB];
    int t = threadIdx.x;
    unsigned sum = 0; u64 key = 0;
    for (int i = 1 + blockIdx.x * RB + t; i <= N; i += gridDim.x * RB) {
        sum += R.sum[i];
        u64 q = ((u64)(unsigned)R.best[i] << 32) | (0xFFFFFFFFu - (unsigned)i);
        if (q > key) key = q;
    }
    s[t] = sum; k[t] = key;
    __syncthreads();
    for (int half = RB / 2; half > 0; half /= 2) {            /* tree reduction inside the block */
        if (t < half) { s[t] += s[t + half]; if (k[t + half] > k[t]) k[t] = k[t + half]; }
        __syncthreads();
    }
    if (t == 0) { atomicAdd(gsum, s[0]); atomicMax(gkey, k[0]); } /* one atomic per block */
}

struct GpuTimer {
    cudaEvent_t a, b;
    void start() { CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b)); CHECK(cudaEventRecord(a)); }
    double stop() {
        float ms; CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
        CHECK(cudaEventElapsedTime(&ms, a, b)); return ms * 1e-3;
    }
};

/* The reduction is part of the measured time; only three small values go back to the host. */
static void finish(int N, Rows R, GpuTimer &tm) {
    unsigned *gs = dev_zeros<unsigned>(1); u64 *gk = dev_zeros<u64>(1);
    int blocks = imin(64, (N - 1) / RB + 1);
    reduce_rows<<<blocks, RB>>>(N, R, gs, gk);
    double t = tm.stop();
    CHECK(cudaGetLastError());
    Result r = result_init(); u64 key;
    CHECK(cudaMemcpy(&r.sum, gs, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&key, gk, sizeof(u64), cudaMemcpyDeviceToHost));
    r.best = (int)(key >> 32);
    if (r.best > 0) {                                         /* best = 0 -> first cell (1,1) */
        r.i = (int)(0xFFFFFFFFu - (unsigned)key);
        CHECK(cudaMemcpy(&r.j, R.j + r.i, sizeof(int), cudaMemcpyDeviceToHost));
    }
    if (getenv("CE403_GPU_MEM")) fprintf(stderr, "gpu_alloc_bytes=%zu\n", g_dev_bytes);
    result_print(&r, t);
}
#endif
