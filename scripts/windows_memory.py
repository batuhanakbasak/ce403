"""Peak memory on Windows for N M ID: process working set (includes DLLs and thread stacks),
per-rank working sets for MPI and the device bytes allocated by the CUDA version.
Usage: python scripts/windows_memory.py N M ID   (Intel MPI on PATH, binaries built)"""
import ctypes as ct
import os
import re
import subprocess
import sys
from pathlib import Path

class Counters(ct.Structure):
    _fields_ = [('size', ct.c_ulong), ('faults', ct.c_ulong), ('peak', ct.c_size_t),
                ('remaining', ct.c_size_t * 7)]
ct.windll.psapi.GetProcessMemoryInfo.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_ulong]

def run(cmd, **env):
    """Run cmd, return (peak working set in kB of the started process, stderr)."""
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          env=dict(os.environ, **env)) as proc:
        info = Counters()
        out, err = proc.communicate()      # handle stays valid until the Popen object closes
        if proc.returncode:
            raise RuntimeError((cmd, err))
        if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(int(proc._handle)), ct.byref(info), ct.sizeof(info)):
            raise ct.WinError()
        return info.peak // 1024, err

n, m, k = sys.argv[1:4]
with Path('logs/memory.log').open('w') as f:
    def log(name, kb):
        print(f'exp=memory version={name} kB={kb}', file=f, flush=True)
    for name in ['seq', 'omp_diag', 'omp_tiled']:
        args = ['512'] if name == 'omp_tiled' else []
        kb, _ = run([str(Path('bin', name + '.exe')), n, m, k, *args], OMP_NUM_THREADS='12')
        log(name, kb)
    # MPI: every rank reports its own peak; the launcher process is not counted
    P = 8
    _, err = run(['mpiexec', '-n', str(P), str(Path('bin/impi/mpi_sw.exe')), n, m, k, '256'], CE403_MEM='1')
    peaks = [int(x) for x in re.findall(r'peak_kB=(\d+)', err)]
    if len(peaks) != P:
        raise RuntimeError(err)
    log(f'mpi_sw_largest_rank_of_{P}', max(peaks))
    log(f'mpi_sw_all_{P}_ranks', sum(peaks))
    # CUDA: host working set plus the device bytes allocated through cudaMalloc
    kb, err = run([str(Path('bin/cuda_opt.exe')), n, m, k, '128', '4'], CE403_GPU_MEM='1')
    log('cuda_opt_host', kb)
    log('cuda_opt_device', int(re.search(r'gpu_alloc_bytes=(\d+)', err).group(1)) // 1024)
