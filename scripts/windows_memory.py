"""Peak process working set on Windows, including DLLs and thread stacks in use."""
import ctypes as ct
import os
import subprocess
import sys
from pathlib import Path

class Counters(ct.Structure):
    _fields_ = [('size', ct.c_ulong), ('faults', ct.c_ulong), ('peak', ct.c_size_t),
                ('remaining', ct.c_size_t * 7)]

with Path('logs/memory.log').open('w') as f:
    for name in ['seq','omp_diag','omp_tiled']:
        with subprocess.Popen([str(Path('bin',name+'.exe')), *sys.argv[1:]],
                              env=dict(os.environ,OMP_NUM_THREADS='12')) as proc:
            if proc.wait():
                raise RuntimeError(name)
            info = Counters()
            if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(int(proc._handle)),ct.byref(info),ct.sizeof(info)):
                raise ct.WinError()
            print(f'exp=memory version={name} kB={info.peak//1024}', file=f)
