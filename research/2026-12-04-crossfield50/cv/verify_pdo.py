"""Enumerate all unordered target-drug contrasts and all independent probe-read pairs."""
import json
import sys
from itertools import combinations,product
from pathlib import Path
from types import SimpleNamespace
import hashlib
import numpy as np
from study import queries
from support import training,PDO


def main(results):
    p=np.load(PDO)
    d=SimpleNamespace(g=p["ids"],t=p["stage"],rep=p["rep"],actions=p["actions"])
    report=json.loads((results/"support.json").read_text())["PDO"]
    order=sorted(range(len(d.actions)),key=lambda i:hashlib.sha256(str(d.actions[i]).encode()).digest())
    squared=[]
    for half in (0,1):
        u=order[half::2]
        tar=np.array(order[1-half::2])
        per={}
        samples=0
        for left,right in combinations(np.unique(d.g),2):
            mask=np.isin(d.g,(left,right));tr=np.flatnonzero(~mask)
            picked,_,c,g,lo,hi,avg,_=training(d,tr,np.array(list(combinations(u,2))),True)
            named=np.unique(picked);ab=np.searchsorted(named,picked);idx=queries(d,tr,np.flatnonzero(mask))
            for i,j in idx:
                if i>j:continue
                grid=[]
                for x in (i,j):
                    choices=[d.rep[x,k,np.isfinite(d.rep[x,k])] for k in named]
                    raw=np.stack(list(product(*choices)))
                    q=(raw-avg[d.t[x]][named])[:,ab[:,0]]-(raw-avg[d.t[x]][named])[:,ab[:,1]]
                    grid.append(np.clip(q@g,lo,hi)@c[:,tar])
                rr=np.nanmean(d.rep[i,tar],1)-np.nanmean(d.rep[j,tar],1)
                truth=np.array([rr[a]-rr[b] for a,b in combinations(range(len(tar)),2)])
                dx=grid[0][:,None]-grid[1][None,:]
                pred=np.stack([dx[...,a]-dx[...,b] for a,b in combinations(range(len(tar)),2)],-1)
                err=np.mean((pred-truth)**2)
                samples+=len(grid[0])*len(grid[1])
                for key in (i,j):per.setdefault(key,[]).append(err)
        avg=np.mean([np.mean([np.mean(v) for k,v in per.items() if d.g[k]==g]) for g in np.unique(d.g)])
        diff=abs(float(np.sqrt(avg))-report[str(half)]["rmse"]["shrink_clip"])
        assert diff<1e-12
        squared.append({"half":half,"joint_probe_draws_enumerated":samples,"abs_scoring_difference":diff})
    (results/"pdo-verification.json").write_text(json.dumps(squared,indent=2))
    print(squared)


if __name__=="__main__":main(Path(sys.argv[1]))
