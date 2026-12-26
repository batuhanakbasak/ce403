/* mpi_pingpong.c - Part B.1: time to send n bytes between rank 0 and rank 1, n = 1 B .. 16 MB.
 * Prints "n=<bytes> time=<one-way seconds>"; the median over many round trips is used. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    if (P != 2) { if (!rank) fprintf(stderr, "run with exactly 2 ranks\n"); MPI_Finalize(); return 1; }
    const int MAXN = 16 << 20;
    char *buf = (char *)calloc(MAXN, 1);
    double *t = (double *)malloc(1000 * sizeof(double));
    for (int n = 1; n <= MAXN; n *= 2) {
        int reps = n <= 65536 ? 1000 : 50, warm = 10;
        MPI_Barrier(MPI_COMM_WORLD);
        for (int k = -warm; k < reps; k++) {
            double t0 = MPI_Wtime();
            if (rank == 0) {
                MPI_Send(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
            }
            if (k >= 0) t[k] = (MPI_Wtime() - t0) / 2.0;
        }
        if (rank == 0) { qsort(t, reps, sizeof(double), cmp); printf("n=%d time=%.9e\n", n, t[reps / 2]); }
    }
    free(buf); free(t);
    MPI_Finalize();
    return 0;
}
