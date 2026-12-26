# Writes logs/hardware_windows.txt (run from the repository root with MPI on PATH).
$o = "logs/hardware_windows.txt"
Get-Date | Out-File $o -Encoding utf8
(Get-CimInstance Win32_OperatingSystem).Caption | Out-File $o -Append -Encoding utf8
Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors | Out-File $o -Append -Encoding utf8
(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory | Out-File $o -Append -Encoding utf8
gcc --version | Select-Object -First 1 | Out-File $o -Append -Encoding utf8
nvcc --version | Out-File $o -Append -Encoding utf8
nvidia-smi -L | Out-File $o -Append -Encoding utf8
nvidia-smi --query-gpu=driver_version,memory.total --format=csv | Out-File $o -Append -Encoding utf8
mpiexec -version | Select-Object -First 2 | Out-File $o -Append -Encoding utf8
"CFLAGS: -O3 -march=native -Wall -Wextra -fopenmp ; NVFLAGS: -arch=sm_89 -O3 ; I_MPI_FABRICS=shm" | Out-File $o -Append -Encoding utf8
