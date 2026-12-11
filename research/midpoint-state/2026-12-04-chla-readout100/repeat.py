"""Rebuild models with the same remote raw inputs and compare prediction arrays."""
import json,os,sys,subprocess,tempfile,shutil
from pathlib import Path
import numpy as np
from direction import dump
base=Path.cwd()
def main():
    path=Path(tempfile.mkdtemp(prefix='lcw_readout_replay_',dir=str(base.parent)))
    for p in base.glob('*.py'):shutil.copy(p,path/p.name)
    (path/'raw').symlink_to(base/'raw');shutil.copy(base/'PROTOCOL.md',path/'PROTOCOL.md');shutil.copy(base/'pdo_extract.json',path/'pdo_extract.json')
    env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(str((base/p).resolve()) for p in env['PYTHONPATH'].split(os.pathsep))
    for cmd in ['run_readout.py CHLA9 PDO PDOsingle PDOreverse Dalin','cross_plate.py','diagnose.py','plate_check.py','audit_run.py']:
        subprocess.run([sys.executable,*cmd.split()],cwd=path,check=True,env=env,stdout=subprocess.DEVNULL)
    arrays=0;maximum=0
    for p in sorted((base/'out').glob('*.npz')):
        x=np.load(p);w=np.load(path/'out'/p.name);assert x.files==w.files
        for k in x.files:
            maximum=max(maximum,float(np.max(abs(x[k]-w[k]))));arrays+=1
    compared=[]
    for p in [*base.glob('*_results.json'),base/'CHLA9_trace.json',base/'PDO_trace.json',base/'locked.json',base/'cross_plate.json',base/'diagnostic.json',base/'plate_check.json']:
        assert json.loads(p.read_text())==json.loads((path/p.name).read_text()),p.name
        compared.append(p.name)
    assert maximum==0.
    dump(base/'replay.json',dict(directory=str(path),numerical_arrays=arrays,maximum_difference=maximum,matching_summaries=sorted(compared)))
if __name__=='__main__':main()

