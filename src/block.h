/* block.h - sequential kernel for one h x w block. Used by omp_tiled.c and mpi_sw.c.
 *
 * On entry  row[0..w-1] = H values just above the block
 *           col[0..h-1] = H values just left of the block
 *           corner      = H value above-left of the block
 * On return row[] = bottom row and col[] = right column of the block,
 * i.e. exactly the borders that the neighbours below and to the right need. */
#ifndef BLOCK_H
#define BLOCK_H
#include "common.h"

static void sw_block(const char *A, const char *B, int h, int w,
                     int *row, int *col, int corner,
                     int i0, int j0,              /* global index of the first cell */
                     Params p, Result *res)
{
    int best = -1, bi = 0, bj = 0;
    uint32_t sum = 0;
    for (int i = 0; i < h; i++) {
        int diag = corner;                        /* H[i-1][j-1] */
        int left = col[i];                        /* H[i][j-1]   */
        corner = col[i];                          /* corner of the next row */
        const char a = A[i];
        for (int j = 0; j < w; j++) {
            int up = row[j];                      /* H[i-1][j]: not overwritten yet */
            int v = diag + (a == B[j] ? p.match : p.mismatch);
            v = imax(v, imax(up, left) + p.gap);
            v = imax(v, 0);
            sum += (uint32_t)v;
            if (v > best) { best = v; bi = i; bj = j; } /* strict: first in row-major */
            row[j] = v;
            diag = up;
            left = v;
        }
        col[i] = left;
    }
    if (best >= 0) {
        Result r = { best, i0 + bi, j0 + bj, sum };
        result_merge(res, &r);
    }
}
#endif
