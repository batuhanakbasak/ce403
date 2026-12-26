/* mpi_sw.c - Part B.2/B.3: pipelined wavefront.
 *
 * Columns are split over the ranks; rows are cut into block rows of height Bh.
 * Message rank r -> r+1 for one block row: msg[0] = corner, msg[1..h] = last column. */
#include <mpi.h>
#include "block.h"
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif


/* Reduction operator for (score, i, j). MPI_MAXLOC carries only one index and on equal scores
 * picks the smallest index, so with j (or the rank) as index it can return a larger i.
 * better() is a total order, hence the operator is associative and commutative. */
static void best_op(void *in, void *inout, int *len, MPI_Datatype *dt) {
    int *a = (int *)in, *b = (int *)inout;
    (void)dt;
    for (int k = 0; k < *len; k++, a += 3, b += 3)
        if (better(a[0], a[1], a[2], b[0], b[1], b[2])) { b[0] = a[0]; b[1] = a[1]; b[2] = a[2]; }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    int N = arg_int(argc, argv, 1, 0), M = arg_int(argc, argv, 2, 0), ID = arg_int(argc, argv, 3, 0);
    int Bh = arg_int(argc, argv, 4, 256);
    check_args(N, M, ID, "mpi_sw N M ID [Bh=256]");
    if (Bh < 1) Bh = 256;
    if (Bh > N) Bh = N;
    Params p = params_for_id(ID);

    /* the first M%P ranks own one extra column; w may be 0 if P > M */
    int w  = M / P + (rank < M % P);
    int j0 = rank * (M / P) + imin(rank, M % P);  /* 0-based first column */
    char *A = make_seq(2 * p.seed, 1, N);
    char *B = make_seq(2 * p.seed + 1, j0 + 1, w); /* only this rank's part of B */
    int *row = (int *)xcalloc((size_t)w, sizeof(int));
    int *msg = (int *)xcalloc((size_t)Bh + 1, sizeof(int));
    Result r = result_init();

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i0 = 0; i0 < N; i0 += Bh) {
        int h = imin(Bh, N - i0);
        if (rank > 0)
            MPI_Recv(msg, h + 1, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        else
            memset(msg, 0, ((size_t)h + 1) * sizeof(int));         /* column 0 of H */
        int corner = msg[0];
        int out_corner = w > 0 ? row[w - 1] : corner;              /* H[i0-1][last col], before update */
        sw_block(A + i0, B, h, w, row, msg + 1, corner, i0 + 1, j0 + 1, p, &r);
        if (rank < P - 1) {
            msg[0] = out_corner;                                   /* msg[1..h] is now the last column */
            MPI_Send(msg, h + 1, MPI_INT, rank + 1, 0, MPI_COMM_WORLD);
        }
    }
    int loc[3] = { r.best, r.i, r.j }, glo[3];
    Result g = result_init();
    MPI_Datatype triple; MPI_Op op;
    MPI_Type_contiguous(3, MPI_INT, &triple); MPI_Type_commit(&triple);
    MPI_Op_create(best_op, 1, &op);
    MPI_Reduce(loc, glo, 1, triple, op, 0, MPI_COMM_WORLD);
    MPI_Reduce(&r.sum, &g.sum, 1, MPI_UINT32_T, MPI_SUM, 0, MPI_COMM_WORLD);
    double t = MPI_Wtime() - t0, tmax;
    MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) { g.best = glo[0]; g.i = glo[1]; g.j = glo[2]; result_print(&g, tmax); }
    MPI_Op_free(&op); MPI_Type_free(&triple);
    free(A); free(B); free(row); free(msg);
#ifdef _WIN32
    if (getenv("CE403_MEM")) {                         /* peak working set of this rank, for the memory table */
        PROCESS_MEMORY_COUNTERS pmc;
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc))
            fprintf(stderr, "rank=%d peak_kB=%zu\n", rank, (size_t)(pmc.PeakWorkingSetSize / 1024));
    }
#endif
    MPI_Finalize();
    return 0;
}
