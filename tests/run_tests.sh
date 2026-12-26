#!/usr/bin/env bash
# Tests every version that has been built (MPI and CUDA are skipped if their binaries are missing).
cd "$(dirname "$0")/.."
set -o pipefail
MPIRUN=${MPIRUN:-mpirun}
fail=0; n=0
strip() { sed 's/ time=.*//'; }
check() { # expected, command...
    local want="$1"; shift
    local got; n=$((n+1))
    if ! got=$("$@" 2>&1 | strip) || [ -z "$want" ] || [ "$got" != "$want" ]; then
        fail=$((fail+1)); echo "FAIL: $*"; echo "   want $want"; echo "   got  $got"
    fi
}
std() { # expected N M ID full?  : all versions of the standard recurrence
    local w="$1" N=$2 M=$3 ID=$4
    check "$w" bin/seq $N $M $ID
    for th in 1 3 4; do export OMP_NUM_THREADS=$th
        [ $((N+M)) -le 10000 ] && check "$w" bin/omp_diag $N $M $ID
        for T in $5; do check "$w" bin/omp_tiled $N $M $ID $T; done
    done
    if [ -x bin/mpi_sw ]; then for P in 1 2 3 4; do for b in $6; do
        check "$w" $MPIRUN -n $P bin/mpi_sw $N $M $ID $b; done; done; fi
    if [ -x bin/cuda_naive ] && [ -z "$NOGPU" ]; then
        check "$w" bin/cuda_naive $N $M $ID
        for T in 32 64 128 256 512; do check "$w" bin/cuda_tiled $N $M $ID $T
            for K in 1 2 4 8; do check "$w" bin/cuda_opt $N $M $ID $T $K; done; done
    fi
}
d3() {
    local w="$1" N=$2 M=$3 ID=$4
    check "$w" bin/d3_seq $N $M $ID
    for th in 1 3 4; do export OMP_NUM_THREADS=$th
        [ $((N+M)) -le 10000 ] && check "$w" bin/d3_omp $N $M $ID 0
        for T in $5; do check "$w" bin/d3_omp $N $M $ID 1 $T; done
    done
    if [ -x bin/d3_cuda ] && [ -z "$NOGPU" ]; then
        check "$w" bin/d3_cuda $N $M $ID 0
        for T in 32 64 128 256; do check "$w" bin/d3_cuda $N $M $ID 1 $T; done
    fi
}
echo "public tests, ID 0"
std "best=4 i=3 j=5 checksum=53" 10 10 0 "1 3 64" "1 3 64"
std "best=22 i=356 j=813 checksum=1026557" 1000 1000 0 "7 64 512" "7 64 2000"
std "best=24 i=1994 j=2135 checksum=6187447" 2000 3000 0 "33 256" "33 256"
std "best=32 i=4969 j=18131 checksum=411094352" 20000 20000 0 "256" "256"
d3 "best=4 i=3 j=5 checksum=53" 10 10 0 "2 3 64"
d3 "best=22 i=356 j=812 checksum=1228663" 1000 1000 0 "7 64 512"
d3 "best=28 i=104 j=2413 checksum=7390761" 2000 3000 0 "33 256"
d3 "best=34 i=10207 j=3470 checksum=489273430" 20000 20000 0 "256"
echo "small and random sizes, IDs 0-15, against the full table"
RANDOM=${SEED:-1}
sizes="1x1 1x2 2x1 1x50 50x1 2x3 3x2 33x32 31x257"
for k in $(seq ${ROUNDS:-25}); do sizes="$sizes $((RANDOM%400+1))x$((RANDOM%400+1))"; done
id=0
for s in $sizes; do N=${s%x*}; M=${s#*x}; id=$(( (id+1) % 16 ))
    std "$(bin/brute $N $M $id | strip)" $N $M $id "1 2 5 37" "1 5 37"
    d3  "$(bin/brute $N $M $id 1 | strip)" $N $M $id "2 3 5 37"
done
echo "$n checks, $fail failed"
[ $fail -eq 0 ]
