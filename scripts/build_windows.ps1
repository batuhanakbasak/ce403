# Run in the repository root in PowerShell. Requires MSYS2 GCC, Python, CUDA and VS C++ tools.
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force bin,logs | Out-Null
if (!(Test-Path bin/impi/Library/bin/mpiexec.exe)) {
    python -m pip install --target bin/impi impi-devel==2021.20.0 impi-rt==2021.20.0
    if ($LASTEXITCODE) {throw 'MPI installation failed'}
}
$env:I_MPI_ROOT="$pwd\bin\impi\Library"
$env:PATH="$env:I_MPI_ROOT\bin;$env:PATH"
$env:I_MPI_FABRICS="shm"
foreach ($s in 'src/seq','src/omp_diag','src/omp_tiled','src/d3_seq','src/d3_omp','tests/brute') {
    gcc -O3 -march=native -Wall -Wextra -fopenmp "$s.c" -o "bin/$(Split-Path $s -Leaf).exe"
    if ($LASTEXITCODE) {throw $s}
}
foreach ($s in 'mpi_sw','mpi_pingpong') {
    gcc -O3 -march=native -I "$env:I_MPI_ROOT\include" "src/$s.c" "$env:I_MPI_ROOT\lib\impi.lib" -lpsapi -o "bin/impi/$s.exe"
    if ($LASTEXITCODE) {throw $s}
}
$vc=(Get-Item 'C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat')[0].FullName
foreach ($s in 'cuda_naive','cuda_tiled','cuda_opt','d3_cuda') {
    cmd.exe /c "call `"$vc`" && nvcc -arch=sm_89 -O3 src\$s.cu -o bin\$s.exe"
    if ($LASTEXITCODE) {throw $s}
}
