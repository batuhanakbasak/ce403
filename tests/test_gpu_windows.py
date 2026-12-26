"""Use Bash to enumerate the original suite, then run GPU checks with bounded concurrency."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,subprocess
source=Path('tests/run_tests.sh').read_text()
source=source[:source.index('check()')] + """
check() {
    case "$2" in
        bin/cuda*|bin/d3_cuda) printf '%s|%s\\n' "$1" "${*:2}" ;;
    esac
}
""" + source[source.index('std()'):]
env=dict(os.environ,PATH=r'C:\msys64\usr\bin;'+os.environ['PATH'])
env.pop('NOGPU',None)
env.pop('ROUNDS',None)
env.pop('SEED',None)
script=Path('bin/enumerate.sh')
script.write_bytes(source.encode())
out=subprocess.check_output([r'C:\msys64\usr\bin\bash.exe',str(script).replace('\\','/')],env=env,text=True)
cases=[line.split('|') for line in out.splitlines() if '|' in line]
if len(cases)!=38*31:
    raise ValueError(len(cases))
def check(pair):
    expected,cmd=pair
    exe,*args=cmd.split()
    got=subprocess.check_output([str(Path(exe+'.exe')),*args],text=True,timeout=60).split(' time=')[0]
    if got!=expected or not expected:
        raise ValueError((cmd,expected,got))
with ThreadPoolExecutor(max_workers=5) as pool:
    for i,_ in enumerate(pool.map(check,cases),1):
        if i%31==0:
            print(i,'GPU comparisons passed',flush=True)
print(len(cases),'checks, 0 failed')
