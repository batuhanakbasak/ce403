# CE-403 Term Project: Smith-Waterman with OpenMP, MPI and CUDA

| Program | Part | Usage |
|---|---|---|
| `bin/seq` | A.1 | `seq N M ID` |
| `bin/omp_diag` | A.2 | `OMP_NUM_THREADS=8 omp_diag N M ID` |
| `bin/omp_tiled` | A.3 | `OMP_NUM_THREADS=8 omp_tiled N M ID [T]` |
| `bin/mpi_pingpong` | B.1 | `mpirun -n 2 mpi_pingpong` |
| `bin/mpi_sw` | B.2-B.3 | `mpirun -n P mpi_sw N M ID [Bh]` |
| `bin/cuda_naive` | C.1 | `cuda_naive N M ID` |
| `bin/cuda_tiled` | C.2 | `cuda_tiled N M ID [T]` |
| `bin/cuda_opt` | C.3 | `cuda_opt N M ID [T] [K]` (tile = T rows, K*T columns) |
| `bin/d3_seq`, `d3_omp`, `d3_cuda` | D3 | `d3_omp N M ID [0=wave, 1=tiled] [T]` |

ID is the personal ID k; seed and scoring values are derived from it.

## Build and test
    make cpu            # gcc with OpenMP
    make mpi            # mpicc
    make cuda           # nvcc
    make test           # public results of ID 0 + random sizes against a full-table reference

`make test` tests whichever binaries exist. If `mpirun` refuses more ranks than cores (Open MPI), use
`MPIRUN="mpirun --oversubscribe" make test`.

## Measurements
    ID=<k> ./run_all.sh cpu       # or mpi, ext, gpu, extgpu, all
    make plots                    # logs -> report/figures, report/results.tex, report/summary.md
    cd report && pdflatex report.tex && pdflatex report.tex

Peak memory needs GNU time (`sudo apt install time`). Plots need matplotlib.

## GPU on Google Colab
Select a GPU runtime, upload the repository, then:

    !make cpu cuda && make test
    !ID=<k> ./run_all.sh gpu && ID=<k> ./run_all.sh extgpu

Copy `logs/gpu.log`, `logs/extgpu.log` and `logs/hardware_*gpu.txt` back into the repository. The GPU part also runs the
sequential version on the same machine, and the CUDA speedups use that run as baseline.

Profiling: `nsys profile -o tiled bin/cuda_opt 100000 100000 <k> 128 4` and
`ncu --kernel-name opt_kernel --launch-count 5 --set full bin/cuda_opt 100000 100000 <k> 128 4`.
## Reproducing the Windows report

The report uses student number 1006761 as a provisional k. Confirm any course-assigned ID before submission. The full-size run is a correctness check. Performance plots use three runs per setting at 10000 by 10000. All programs run on the same laptop. Keep the two data sets separate.

From PowerShell in the project root, use MSYS2 GCC on PATH, Visual Studio C++ tools, CUDA 13.5, Python with pip and matplotlib, and MSYS2 Bash. The build script installs Intel MPI locally in bin/impi. Dot-source it to retain the MPI environment. The CUDA architecture is set for the RTX 4060 Laptop GPU.

    . .\scripts\build_windows.ps1
    $env:PATH = "C:\msys64\usr\bin;$env:PATH"
    C:\msys64\usr\bin\bash.exe tests/run_tests.sh
    python tests/test_mpi_windows.py
    python tests/test_analysis.py
    python scripts/windows_runs.py 1006761 100000 1 --verify
    python scripts/windows_memory.py 10000 10000 1006761
    python scripts/windows_runs.py 1006761 10000 3
    python scripts/analyze.py
    tectonic report/report.tex

The Windows MPI binaries live in bin/impi and have their own tests. The Bash suite covers CPU and CUDA. To reproduce the separate test logs, run Bash with NOGPU=1 and then run python tests/test_gpu_windows.py. The latter enumerates the GPU cases in the Bash suite and runs up to five checks in parallel. Do not overlap correctness checks with timing sweeps. The first three arguments to windows_runs.py are ID, square dimension and repetition count. These commands replace the corresponding logs. Archive prior measurements before rerunning. The report narrative, verification table and profile interpretation describe this run and must be updated when inputs change. Analyze only one set of logs at a time. On Linux use an empty logs directory for a fresh experiment.

Nsight Systems trace reproduction with nsys on PATH:

    nsys profile --trace=cuda --sample=none --export=sqlite -o bin/trace bin\cuda_opt.exe 10000 10000 1006761 128 4
    python scripts/profile.py bin/trace.sqlite

The original trace is logs/trace.nsys-rep. Nsight Compute access was unavailable (logs/ncu.txt).

