"""Re-measure only the sequential baseline and replace its lines in logs/windows.log.
Used when the original sequential repetitions were disturbed (a process stall). The replaced
lines are kept in logs/old_n100000_run2/seq_disturbed.txt. Usage: python scripts/windows_redo_seq.py ID N REPS"""
import subprocess, sys
from pathlib import Path
k, n, reps = sys.argv[1:4]
log = Path('logs/windows.log')
lines = log.read_text(encoding='utf-8-sig').splitlines()
old = [l for l in lines if l.startswith('exp=seq ')]
rest = [l for l in lines if not l.startswith('exp=seq ')]
new = []
for rep in range(1, int(reps) + 1):
    out = subprocess.check_output([str(Path('bin/seq.exe')), n, n, k], text=True).strip()
    new.append(f'exp=seq id={k} N={n} M={n}  rep={rep} {out}')
    print(new[-1], flush=True)
ref = old[0].split(' time=')[0].split('rep=1 ')[1]
if any(l.split(' time=')[0].split('rep=')[1][2:] != ref for l in new):
    raise ValueError('sequential result differs from the original run')
Path('logs/old_n100000_run2').mkdir(exist_ok=True)
Path('logs/old_n100000_run2/seq_disturbed.txt').write_text('\n'.join(old) + '\n')
log.write_text('\n'.join(new + rest) + '\n')
