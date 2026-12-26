/* common.h - code shared by every version (sequence generator, parameters, output). */
#ifndef COMMON_H
#define COMMON_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

/* ---- generator from Section 2.1 of the handout (unchanged) ---- */
HD static inline uint32_t fmix32(uint32_t x) {
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}
HD static inline char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}

/* ---- personal parameters (Section 3) ---- */
typedef struct { int match, mismatch, gap; uint32_t seed; } Params;

static inline Params params_for_id(int k) {
    static const int ma[8] = { 2, 3, 2, 3, 2, 3, 2, 3};
    static const int mi[8] = {-3,-3,-2,-4,-4,-3,-3,-4};
    static const int ga[8] = {-4,-5,-4,-5,-3,-6,-5,-6};
    Params p = { ma[k % 8], mi[k % 8], ga[k % 8], 1000u * (uint32_t)k + 17u };
    return p;
}

/* ---- result and tie-break ---- */
typedef struct { int best, i, j; uint32_t sum; } Result;

/* H >= 0 everywhere, so if no cell is positive the first cell (1,1) holds the best value 0. */
static inline Result result_init(void) { Result r = {0, 1, 1, 0}; return r; }

/* total order: larger score, then smaller i, then smaller j */
static inline int better(int s1, int i1, int j1, int s2, int i2, int j2) {
    if (s1 != s2) return s1 > s2;
    if (i1 != i2) return i1 < i2;
    return j1 < j2;
}
static inline void result_merge(Result *a, const Result *b) {
    if (better(b->best, b->i, b->j, a->best, a->i, a->j)) {
        a->best = b->best; a->i = b->i; a->j = b->j;
    }
    a->sum += b->sum;
}
static inline void result_print(const Result *r, double t) {
    printf("best=%d i=%d j=%d checksum=%u time=%.6f\n", r->best, r->i, r->j, r->sum, t);
}

static inline int imax(int a, int b) { return a > b ? a : b; }
static inline int imin(int a, int b) { return a < b ? a : b; }

/* ---- helpers for main() ---- */
static inline void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(1); }
    return p;
}
/* characters first..first+n-1 of a sequence; element 0 of the result is character "first" */
static inline char *make_seq(uint32_t sid, int first, int n) {
    char *s = (char *)xcalloc((size_t)n, 1);
    for (int k = 0; k < n; k++) s[k] = seq_char(sid, (uint32_t)(first + k));
    return s;
}
static inline int arg_int(int argc, char **argv, int k, int def) {
    return argc > k ? atoi(argv[k]) : def;
}
static inline void check_args(int N, int M, int ID, const char *usage) {
    if (N < 1 || M < 1 || ID < 0) { fprintf(stderr, "usage: %s\n", usage); exit(1); }
}
#endif
