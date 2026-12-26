"""Safety checks for the log-to-report pipeline."""
from pathlib import Path
import subprocess,sys,tempfile
with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    target=p/'results.tex'
    target.write_text('preserve')
    row='exp=seq id=1 N=10 M=10 rep=1 best=4 i=3 j=5 checksum=53 time=0.01\n'
    for sample in ['',row+'exp=seq FAILED',row+row.replace('53','54'),row+row.replace('N=10','N=20'),row.replace('0.01','0')]:
        (p/'input.log').write_text(sample)
        result=subprocess.run([sys.executable,'scripts/analyze.py',d,d],capture_output=True,text=True)
        if result.returncode!=1 or 'Traceback' in result.stderr or target.read_text()!='preserve':
            raise AssertionError((sample,result))
        print(result.stderr.strip())
print('5 rejection checks passed')
