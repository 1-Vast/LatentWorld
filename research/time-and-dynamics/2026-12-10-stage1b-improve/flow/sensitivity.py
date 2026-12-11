"""Fixed-winner optimization/seed sensitivity. No further selection on test."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import run

def main(formal, out):
    frozen=json.loads((out/'summary.json').read_text())
    data=run.Data(formal)
    res={}
    started=time.perf_counter()
    orig_torch_seed, orig_default_rng = torch.manual_seed,np.random.default_rng
    for seed,updates in [(3103,220),(3102,1000)]:
        # Original script fixes init, CFM bridge and sampling draws separately.
        # Apply an offset to both RNG calls only inside training; all data axes remain fixed.
        torch.manual_seed = lambda s:orig_torch_seed(s+seed-3102)
        np.random.default_rng = lambda s:orig_default_rng(s+seed-3102)
        cache={}
        for study in ('Cuomo','Jerber'):
            for mode in ('open','direct'):
                name=frozen[study][mode+'_val']['winner']
                key=(name,mode)
                direct=mode=='direct'
                if key not in cache:
                    cfg=next(q for q in run.ROUNDS if q[0]==name)
                    cache[key]=run.fit(data,cfg,direct,updates)
                    torch.save(cache[key].state_dict(),out/f'sensitivity_{seed}_{updates}_{name}_{mode}.pt')
                for split in ('val','test'):
                    score,arr=run.evaluate(data,cache[key],direct,split,study,audit=False)
                    k=f'{seed}/{updates}/{study}/{mode}/{split}'
                    res[k]=score['own']
                    np.savez_compressed(out/f'sensitivity_{seed}_{updates}_{study}_{mode}_{split}.npz',**arr)
        torch.manual_seed=orig_torch_seed;np.random.default_rng=orig_default_rng
    res['seconds']=time.perf_counter()-started
    (out/'sensitivity.json').write_text(json.dumps(res,indent=2))
    print({k:round(q['rmse'],5) for k,q in res.items() if k.endswith('test')})
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
