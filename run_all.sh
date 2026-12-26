#!/usr/bin/env bash
# Runs all measurements and writes raw logs. Usage:  ID=<k> ./run_all.sh [cpu|mpi|gpu|ext|extgpu|all]
# Settings (environment variables):
#   ID        your personal ID (required)          N, M     problem size (default 100000)
#   REPS      runs per setting (default 5)         THREADS  default 1 2 4 ... up to all cores
#   PROCS     default 1 2 4 ... up to all cores    MPIRUN   e.g. "mpirun --bind-to core"
#   T_OMP, BH block sizes used in the scaling runs; choose them from the cpu / mpi sweeps
set -u
cd "$(dirname "$0")"
[ -n "${ID:-}" ] || { echo "Set your personal ID, e.g.  ID=5 ./run_all.sh cpu"; exit 1; }
N=${N:-100000}; M=${M:-100000}; REPS=${REPS:-5}; MPIRUN=${MPIRUN:-mpirun}
T_OMP=${T_OMP:-512}; BH=${BH:-256}
cores=$( (lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l) )
[ "$cores" -ge 1 ] 2>/dev/null || cores=$(nproc)
pow2() { local c=1 l=""; while [ $c -lt "$1" ]; do l="$l $c"; c=$((c*2)); done; echo "$l $1"; }
THREADS=${THREADS:-$(pow2 "$cores")}; PROCS=${PROCS:-$(pow2 "$cores")}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close} OMP_PLACES=${OMP_PLACES:-cores}
mkdir -p logs

hardware() { { date; uname -a; lscpu; free -h; gcc --version | head -1; mpirun --version 2>&1 | head -2
    command -v nvidia-smi >/dev/null && nvidia-smi; command -v nvcc >/dev/null && nvcc --version
    grep -E '^(CFLAGS|NVFLAGS)' Makefile; } > "logs/hardware_$1.txt" 2>&1; }
start() { LOG=logs/$1.log; : > "$LOG"; hardware "$1"; echo "== $1 -> $LOG"; }
# run <exp> "<extra key=val>" <n> <m> command...   appends REPS lines "exp=.. key=val.. best=.. time=.."
run() { local exp=$1 extra=$2 n=$3 m=$4; shift 4
    for r in $(seq "$REPS"); do
        out=$("$@" 2>>logs/errors.txt | grep '^best=') || { echo "FAILED: $*"; out="FAILED"; }
        echo "exp=$exp id=$ID N=$n M=$m $extra rep=$r $out" | tee -a "$LOG"
    done; }
peak() { # peak memory in kB with GNU time
    [ -x /usr/bin/time ] || { echo "GNU time missing: peak memory not measured"; return; }
    local name=$1; shift; echo "exp=memory version=$name kB=$( { /usr/bin/time -f %M "$@" >/dev/null; } 2>&1 | tail -1)" | tee -a "$LOG"; }

cpu() { start cpu
    run seq "" $N $M bin/seq $N $M $ID
    for T in 64 128 256 512 1024 2048; do
        OMP_NUM_THREADS=$cores run omp_tilesize "T=$T threads=$cores" $N $M bin/omp_tiled $N $M $ID $T; done
    for t in $THREADS; do
        OMP_NUM_THREADS=$t run omp_diag "threads=$t" $N $M bin/omp_diag $N $M $ID
        OMP_NUM_THREADS=$t run omp_tiled "threads=$t T=$T_OMP" $N $M bin/omp_tiled $N $M $ID $T_OMP; done
    export OMP_NUM_THREADS=$cores
    peak seq bin/seq $N $M $ID; peak omp_diag bin/omp_diag $N $M $ID; peak omp_tiled bin/omp_tiled $N $M $ID $T_OMP; }
mpi() { start mpi
    for r in $(seq "$REPS"); do $MPIRUN -n 2 bin/mpi_pingpong | sed "s/^/exp=pingpong rep=$r /" | tee -a "$LOG"; done
    local P; P=$(echo $PROCS | awk '{print $NF}')
    for b in 16 32 64 128 256 512 1024 2048 4096; do
        run mpi_bh "P=$P Bh=$b" $N $M $MPIRUN -n $P bin/mpi_sw $N $M $ID $b; done
    for p in $PROCS; do
        run mpi_strong "P=$p Bh=$BH" $N $M $MPIRUN -n $p bin/mpi_sw $N $M $ID $BH
        local m=$((M / P * p)); run mpi_weak "P=$p Bh=$BH" $N $m $MPIRUN -n $p bin/mpi_sw $N $m $ID $BH; done
    # the largest process of the job is reported
    peak mpi_sw $MPIRUN -n $P bin/mpi_sw $N $M $ID $BH; }
gpu() { start gpu
    run seq_gpuhost "" $N $M bin/seq $N $M $ID
    run cuda_naive "" $N $M bin/cuda_naive $N $M $ID
    for T in 32 64 128 256 512; do
        run cuda_tiled "T=$T K=1" $N $M bin/cuda_tiled $N $M $ID $T
        for K in 1 2 4 8; do run cuda_opt "T=$T K=$K" $N $M bin/cuda_opt $N $M $ID $T $K; done; done; }
ext() { start ext
    run d3_seq "" $N $M bin/d3_seq $N $M $ID
    for t in $THREADS; do
        OMP_NUM_THREADS=$t run d3_omp_wave "threads=$t" $N $M bin/d3_omp $N $M $ID 0
        OMP_NUM_THREADS=$t run d3_omp_tiled "threads=$t T=$T_OMP" $N $M bin/d3_omp $N $M $ID 1 $T_OMP; done; }
extgpu() { start extgpu
    run d3_seq_gpuhost "" $N $M bin/d3_seq $N $M $ID
    run d3_cuda_wave "" $N $M bin/d3_cuda $N $M $ID 0
    for T in 32 64 128 256; do run d3_cuda_tiled "T=$T K=4" $N $M bin/d3_cuda $N $M $ID 1 $T; done; }

case ${1:-all} in
    cpu|mpi|gpu|ext|extgpu) $1 ;;
    all) cpu; mpi; ext; if [ -x bin/cuda_opt ]; then gpu; extgpu; fi ;;
    *) echo "unknown part: $1"; exit 1 ;;
esac
