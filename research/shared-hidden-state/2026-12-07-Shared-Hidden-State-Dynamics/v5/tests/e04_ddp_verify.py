import hashlib,json
from pathlib import Path
import numpy as np
import torch

def equal(a,b):
    if isinstance(a,torch.Tensor): return torch.equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,np.ndarray): return np.array_equal(a,b)
    return a==b

def load(name):
    return torch.load(Path('ddp_check')/name/'latest.pt',map_location='cpu',weights_only=False)

report={}
for mode in ('ae','jepa','cuda'):
    full,resumed,world=(mode+'_full',mode+'_resume',2) if mode!='cuda' else ('cuda','cuda_original',1)
    a,b=load(full),load(resumed)
    assert a['world']==b['world']==world and a['step']==b['step']==24
    keys=('model','optimizer','teacher','seen','training','data')
    checks={k:equal(a[k],b[k]) for k in keys}
    assert all(checks.values()),checks
    metrics=[json.loads(row) for row in (Path('ddp_check')/full/'metrics.jsonl').read_text().splitlines()]
    report[mode]=dict(world=world,step=24,unique_cells=int(a['seen'].sum()),presentations=metrics[-1]['cell_presentations'],initial_rmse=metrics[0]['mask_log1p_rmse'],final_rmse=metrics[-1]['mask_log1p_rmse'],checks=checks)
Path('ddp_check/result.json').write_text(json.dumps(report,indent=2)+chr(10))
