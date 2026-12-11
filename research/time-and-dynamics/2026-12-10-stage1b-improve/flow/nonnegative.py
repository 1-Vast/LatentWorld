"""Audit the RNA support constraint on the existing frozen winners."""
import json
import sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1])
formal,external=map(np.load,sys.argv[2:4])
levels=np.array([.1,.3,.5,.7,.9])
result={}
for name in ('Cuomo','Jerber','HUES8'):
    f=external if name=='HUES8' else formal
    for mode in ('open','direct'):
        data=np.load(root/(f'external_{mode}.npz' if name=='HUES8' else f'winner_{name}_{mode}_test.npz'))
        i=data['i']; group=f['group_id'][i]; truth=data['truth']
        forecast=np.stack([np.quantile(np.maximum(0,x),levels,axis=0).T.ravel() for x in data['cloud']])
        rmse=np.sqrt(np.mean((forecast-truth)**2,axis=1))
        result[name+'/'+mode]=float(np.mean([rmse[group==g].mean() for g in np.unique(group)]))
        del data
(root/'nonnegative.json').write_text(json.dumps(result,indent=2));print(result)
