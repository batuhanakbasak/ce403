import subprocess as sp
import random
rng = random.Random(1)
cases = [(10,10,0),(1000,1000,0),(2000,3000,0),(20000,20000,0),(1,1,1),(1,2,2),(2,1,3),(31,257,4)]
cases += [(rng.randint(1,400),rng.randint(1,400),k) for k in range(16)]
def result(*args):
    return sp.check_output([str(a).replace('/',chr(92)) for a in args],text=True,timeout=60).strip().split(' time=')[0]
count = 0
for n,m,k in cases:
    ref = result('bin/seq.exe' if n==20000 else 'bin/brute.exe',n,m,k)
    for p in (1,2,3,4,8,12):
        b = 256 if n==20000 else [1,5,37,512,7,64][(1,2,3,4,8,12).index(p)]
        got = result('mpiexec','-n',p,'bin/impi/mpi_sw.exe',n,m,k,b)
        if got!=ref: raise RuntimeError((n,m,k,p,b,got,ref))
        count+=1
    print(n,m,k,ref,flush=True)
print(count,'MPI checks passed')
