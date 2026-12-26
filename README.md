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

Results in `report/report.pdf` use the student number k = 1006761 as a provisional project ID, N = M = 100000 and five repetitions per setting, measured on one
laptop (Intel Core i5-12500H, RTX 4060 Laptop GPU, Windows 11). Older data sets are kept under `logs/old_*` and are not read by
`scripts/analyze.py`.

Requirements: MSYS2 (GCC, `C:\msys64`), Visual Studio C++ tools, CUDA 13.5, Python 3 with `matplotlib` (the build script
installs Intel MPI locally in `bin/impi` with pip) and `tectonic` (or any LaTeX) for the PDF. The CUDA architecture in
`scripts/build_windows.ps1` is `sm_89`; change it for another GPU.

### One command (build, test, measure, profile, plot, report)

From PowerShell in the repository root:

    powershell -ExecutionPolicy Bypass -File scripts/windows_all.ps1

Options: `-Id 1006761 -N 100000 -Reps 5`, `-SkipTests`, `-SkipMeasure`, `-SkipProfile`. The full run takes roughly an hour; do
not run anything else meanwhile, because concurrent work disturbs the timings. It replaces `logs/windows.log` and
`logs/memory.log`, so move the old ones away first. The Nsight Compute step needs GPU performance counters enabled for all
users (NVIDIA Control Panel, Developer, Manage GPU Performance Counters). `bin/impi/Library/bin/mpiexec.exe` is used instead of `mpirun`.

### Step by step

    . .\scripts\build_windows.ps1                       # build all programs into bin\ (dot-source: keeps the MPI environment)
    $env:PATH = "C:\msys64\usr\bin;$env:PATH"
    bash tests/run_tests.sh                              # CPU and CUDA tests, must end with "0 failed"
    python tests/test_mpi_windows.py                     # MPI tests with 1, 2, 3, 4, 8 and 12 ranks
    python tests/test_gpu_windows.py                     # the CUDA cases again, five in parallel
    python tests/test_analysis.py                        # the analysis script rejects bad logs
    python scripts/windows_runs.py 1006761 100000 5      # all timings -> logs/windows.log
    python scripts/windows_memory.py 100000 100000 1006761   # peak memory -> logs/memory.log
    python scripts/analyze.py                            # logs -> report/figures, report/results.tex, report/summary.md
    cd report; ..\bin\tectonic.exe report.tex

Nsight Systems and Nsight Compute for the fastest CUDA setting:

    nsys profile --trace=cuda --sample=none --export=sqlite -o bin/fast bin\cuda_opt.exe 100000 100000 1006761 256 2
    python scripts/profile.py bin/fast.sqlite fast
    ncu --kernel-name opt_kernel --launch-skip 292 --launch-count 1 --set full bin\cuda_opt.exe 100000 100000 1006761 256 2

Do not overlap correctness checks with timing runs. Windows MPI binaries are in `bin/impi`. The Makefile and
`run_all.sh` above are for Linux (`mpicc`, `mpirun`); they were not used for the reported Windows data.

The report narrative describes this data set and must be updated when the inputs change.
