"""Windows experiments. Run from the repository root with Intel MPI on PATH."""
import os, subprocess, sys
from pathlib import Path

k, n, reps = map(int,sys.argv[1:4])
full = '--verify' in sys.argv
log = Path('logs') / ('full-size.txt' if full else 'windows.log')
answers = {}
WEAK_COLS = 12500   # weak scaling: columns per rank, so M = 12500*P (100000 at P = 8)
def run(exp, exe, *args, threads=1, ranks=None, m=n, **settings):
    cmd = [str(Path('bin', 'impi' if ranks else '', exe+'.exe')),n,m,k,*args]
    if ranks:
        cmd = ['mpiexec','-n',ranks,*cmd]
        settings['P'] = ranks
    if 'omp' in exp:
        settings['threads'] = threads
    for rep in range(1,reps+1):
        out = subprocess.check_output(list(map(str,cmd)),text=True,env=dict(os.environ,OMP_NUM_THREADS=str(threads))).strip()
        key = exp.startswith('d3'),m
        result = out.split(' time=')[0]
        if not out.startswith('best=') or answers.setdefault(key,result)!=result:
            raise ValueError((cmd,out,answers))
        opts = ' '.join(f'{a}={b}' for a,b in settings.items())
        print(f'exp={exp} id={k} N={n} M={m} {opts} rep={rep} {out}',file=f,flush=True)

with log.open('w') as f:
    run('seq','seq')
    if not full:
        for t in [64,128,256,512,1024,2048]:
            run('omp_tilesize','omp_tiled',t,threads=12,T=t)
    for p in ([8] if full else [1,2,4,8,12]):
        run('omp_diag','omp_diag',threads=p)
        run('omp_tiled','omp_tiled',512,threads=p,T=512)
    if not full:
        for r in range(1,reps+1):
            for line in subprocess.check_output(['mpiexec','-n','2',str(Path('bin/impi/mpi_pingpong.exe'))],text=True).splitlines():
                print(f'exp=pingpong rep={r} {line}',file=f)
        for b in [16,32,64,128,256,512,1024,2048,4096]:
            run('mpi_bh','mpi_sw',b,ranks=8,Bh=b)
    for p in ([8] if full else [1,2,4,8,12]):
        run('mpi_strong','mpi_sw',256,ranks=p,Bh=256)
        if not full:
            run('mpi_weak','mpi_sw',256,ranks=p,Bh=256,m=WEAK_COLS*p)
    run('cuda_naive','cuda_naive')
    for t in ([128] if full else [32,64,128,256,512]):
        run('cuda_tiled','cuda_tiled',t,T=t,K=1)
        for mult in ([4] if full else [1,2,4,8]):
            run('cuda_opt','cuda_opt',t,mult,T=t,K=mult)
    run('d3_seq','d3_seq')
    for p in ([8] if full else [1,2,4,8,12]):
        run('d3_omp_wave','d3_omp',0,threads=p)
        run('d3_omp_tiled','d3_omp',1,512,threads=p,T=512)
    run('d3_cuda_wave','d3_cuda',0)
    for t in ([128] if full else [32,64,128,256]):
        run('d3_cuda_tiled','d3_cuda',1,t,T=t,K=4)
