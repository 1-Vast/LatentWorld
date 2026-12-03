"""Separate development locks are written before any outer confirmations."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,json,os
folder=Path(__file__).resolve().parent
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
jobs=[(j,d) for j in range(3) for d in ('open','direct')]
def execute(job):
    fold,mode,part=job
    with (folder/f'{fold}-{mode}-{part}.log').open('w') as log:
        subprocess.run([sys.executable,'-u',str(folder/'run.py'),str(fold),mode,part],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
for part in ('search','confirm'):
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(execute,[(j,d,part) for j,d in jobs]))
    (folder/(part+'.OK')).write_text('complete\n')
