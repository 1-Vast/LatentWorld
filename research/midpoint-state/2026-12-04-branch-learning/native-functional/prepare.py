import hashlib
import json
import sys
from pathlib import Path
import numpy as np

parent=Path('/root/autodl-tmp/lcw_branch_function_20261204.WfLjz3')
sys.path.insert(0,str(parent))
from fit import panels

summary={}
for tag,ids,stage,x,mid,rep,acts in panels():
    f=Path(tag+'-input.npz')
    np.savez_compressed(f,ids=np.asarray(ids).astype(str),stage=np.asarray(stage).astype(str),
        start=x,mid=mid,rep=rep,actions=np.asarray(acts).astype(str))
    summary[tag]=dict(shape=list(rep.shape),origins=np.unique(ids).tolist(),stage=np.unique(stage).tolist(),
        source_sha=hashlib.sha256(f.read_bytes()).hexdigest())
Path('input.json').write_text(json.dumps(summary,indent=2))
print(summary)
