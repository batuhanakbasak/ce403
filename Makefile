CC     ?= gcc
MPICC  ?= mpicc
NVCC   ?= nvcc
CFLAGS ?= -O3 -march=native -Wall -Wextra
NVFLAGS ?= -O3

CPU  = bin/seq bin/omp_diag bin/omp_tiled bin/d3_seq bin/d3_omp bin/brute
MPI  = bin/mpi_sw bin/mpi_pingpong
CUDA = bin/cuda_naive bin/cuda_tiled bin/cuda_opt bin/d3_cuda

all: cpu mpi cuda
cpu: $(CPU)
mpi: $(MPI)
cuda: $(CUDA)

bin/%: src/%.c src/common.h src/block.h | bin
	$(CC) $(CFLAGS) -fopenmp $< -o $@
bin/brute: tests/brute.c src/common.h | bin
	$(CC) $(CFLAGS) $< -o $@
bin/mpi_%: src/mpi_%.c src/common.h src/block.h | bin
	$(MPICC) $(CFLAGS) $< -o $@
bin/%: src/%.cu src/common.h src/cuda_common.h | bin
	$(NVCC) $(NVFLAGS) $< -o $@
bin:
	mkdir -p bin

# correctness: public results of ID 0, then random sizes against the full-table reference
test: cpu
	bash tests/run_tests.sh
plots:
	python3 scripts/analyze.py
clean:
	rm -rf bin
.PHONY: all cpu mpi cuda test plots clean
