"""Strict replay from numeric data. Existing snapshots should be kept in another copy."""
from pathlib import Path
import sys, subprocess, os, hashlib
import pandas as pd
if not __debug__:raise RuntimeError('Assertions must be enabled')
os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
root=Path('r2/out')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(s):
    print('Running',s,flush=True)
    subprocess.run([sys.executable,'-B',s],check=True)
before={p:digest(p) for p in root.glob('*.csv')}
old=pd.read_csv(root/'bounds.csv')
run('check_release.py')
for name in ('audit','session_audit','summaries','support_stats','mechanism','extra','verify','categories'):
    run('r2/'+name+'.py')
for p,h in before.items():
    if p.name in ['composition.csv','bounds.csv','class_witness.csv','classes.csv']:continue
    assert digest(p)==h,p
print('Stored-run checks complete',flush=True)
if '--stored' not in sys.argv:
    run('r2/bounds.py')
    run('r2/verify.py')
    new=pd.read_csv(root/'bounds.csv')
    fields=['scope','mode','slack','goal','side','K','score','rate']
    pd.testing.assert_frame_equal(old[fields],new[fields],check_exact=True)
    assert not new.duplicated(fields[:5]).any()
    print('Independent solve matched all',len(new),'pooled endpoints')
print('R2 REPLAY PASS')
