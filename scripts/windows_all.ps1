# One command: build, test, measure, profile, plot and typeset the report on Windows.
#   powershell -ExecutionPolicy Bypass -File scripts/windows_all.ps1 [-Id 1006761] [-N 100000] [-Reps 5] [-SkipTests] [-SkipMeasure] [-SkipProfile]
# Run from the repository root with MSYS2 GCC, Visual Studio C++ tools, CUDA, Python (matplotlib, pymupdf optional) and tectonic available.
# Existing logs/windows.log and logs/memory.log are replaced: archive them first. Do not run anything else while it measures.
param([int]$Id = 1006761, [int]$N = 100000, [int]$Reps = 5, [switch]$SkipTests, [switch]$SkipMeasure, [switch]$SkipProfile)
$ErrorActionPreference = 'Stop'
function Step($name, [scriptblock]$body) {
    Write-Host "== $name"; & $body
    if ($LASTEXITCODE) { throw "step failed: $name" }
}
Step 'build' { . .\scripts\build_windows.ps1 }
$env:I_MPI_ROOT = "$pwd\bin\impi\Library"; $env:PATH = "$env:I_MPI_ROOT\bin;$env:PATH"; $env:I_MPI_FABRICS = 'shm'
if (!$SkipTests) {
    $env:PATH = "C:\msys64\usr\bin;$env:PATH"
    Step 'shell tests (CPU and CUDA)' { C:\msys64\usr\bin\bash.exe tests/run_tests.sh 2>&1 | Out-File -Encoding utf8 logs/shell-tests.txt; Get-Content logs/shell-tests.txt -Tail 3; if ($LASTEXITCODE) {throw 'shell tests'} ; if (-not (Select-String -Path logs/shell-tests.txt -Pattern ' 0 failed')) {throw 'tests failed'} ; $global:LASTEXITCODE = 0 }
    Step 'MPI tests' { python tests/test_mpi_windows.py 2>&1 | Out-File -Encoding utf8 logs/mpi-tests.txt; Get-Content logs/mpi-tests.txt -Tail 2 }
    Step 'GPU tests' { python tests/test_gpu_windows.py 2>&1 | Out-File -Encoding utf8 logs/gpu-tests.txt; Get-Content logs/gpu-tests.txt -Tail 2 }
    Step 'analysis tests' { python tests/test_analysis.py 2>&1 | Out-File -Encoding utf8 logs/analysis-tests.txt; Get-Content logs/analysis-tests.txt -Tail 2 }
}
if (!$SkipMeasure) {
    Step 'hardware' { powershell -NoProfile -ExecutionPolicy Bypass -File scripts/windows_hardware.ps1 }
    Step 'measurements' { python scripts/windows_runs.py $Id $N $Reps }
    Step 'memory' { python scripts/windows_memory.py $N $N $Id }
}
if (!$SkipProfile) {
    $nsys = (Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Systems*\target-windows-x64\nsys.exe')[0].FullName
    Step 'Nsight Systems' { & $nsys profile --trace=cuda --sample=none --export=sqlite --force-overwrite=true -o bin/fast bin\cuda_opt.exe $N $N $Id 256 2; Copy-Item bin/fast.nsys-rep logs/fast.nsys-rep -Force; python scripts/profile.py bin/fast.sqlite fast }
    $ncu = (Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Compute*\target\windows-desktop-win7-x64\ncu.exe')[0].FullName
    # needs GPU performance counters enabled for all users (NVIDIA Control Panel > Developer); the step fails otherwise
    Step 'Nsight Compute' { & $ncu --kernel-name opt_kernel --launch-skip 292 --launch-count 1 --set full bin\cuda_opt.exe $N $N $Id 256 2 *> logs/ncu.txt; if (Select-String -Path logs/ncu.txt -Pattern 'ERR_NVGPUCTRPERM') {throw 'GPU counters not permitted'}; $global:LASTEXITCODE = 0 }
}
Step 'plots and tables' { python scripts/analyze.py }
Step 'report' {
    $tex = Get-Command tectonic -ErrorAction SilentlyContinue
    $exe = if ($tex) { $tex.Source } elseif (Test-Path bin\tectonic.exe) { (Resolve-Path bin\tectonic.exe).Path } else { throw 'tectonic not found: install it or put tectonic.exe in bin\' }
    Push-Location report; & $exe report.tex; Pop-Location
}
Write-Host 'done: report/report.pdf'
