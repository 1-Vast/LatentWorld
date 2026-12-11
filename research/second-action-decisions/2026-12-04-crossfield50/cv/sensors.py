"""Matched measurement-budget replay, after the measured-RNA gate."""
import hashlib
import json
import pickle
import sys
from pathlib import Path
from itertools import combinations

import numpy as np
from study import load, by_stage, center, probes, decoder


def score_panel(d,root):
    # Disjoint target and measurement menus; random relabellings preserve shared drugs.
    order=sorted(range(len(d.actions)),key=lambda i:hashlib.sha256(str(d.actions[i]).encode()).digest())
    result={}
    for half in range(2):
        pool=np.array(order[half::2])
        targets=np.array(order[1-half::2])
        edges=np.array(list(combinations(pool,2)))
        stored=[]
        for path in sorted(root.glob("fold-*.pkl")):
            f=pickle.load(path.open("rb"))
            tr=f["train"];i,j=f["test_pairs"].T
            rep=d.rep[tr]
            yy=center(rep-by_stage(d.rep,d.t,tr,d.t[tr]))
            eligible=edges[probes(yy,edges,"replica",min(3,len(edges)))]
            contexts=by_stage(d.rep,d.t,tr,d.t[i])
            base=contexts.mean(2)
            rng=np.random.default_rng(8047+half)
            matched=[eligible]
            for _ in range(32):
                ren=dict(zip(pool,rng.permutation(pool)))
                matched.append(np.array([(ren[a],ren[b]) for a,b in eligible]))
            lookup={tuple(v):h for h,v in enumerate(f["test_pairs"])}
            reverse=[lookup[b,a] for a,b in zip(i,j)]
            shift=d.rep[i]-contexts
            test=[]
            for p in [None]+matched:
                err=[]
                if p is not None:
                    a,b=p.T
                    readout=decoder(yy,p)[:,targets]
                for r in range(3):
                    other=(d.rep[i].sum(2)-d.rep[i,: ,r])[:,targets]/2
                    pred=base[:,targets]
                    if p is not None:
                        pred=pred+(shift[:,a,r]-shift[:,b,r])@readout
                    e=center(pred-pred[reverse]-other+other[reverse])
                    err.append(2*(e**2).sum(1)/(len(targets)-1))
                test.append(np.mean(err,axis=0))
            stored.append((i,np.array(test).T))
        all_i=np.concatenate([x for x,_ in stored]);sq=np.concatenate([v for _,v in stored])
        origin=[]
        for g in np.unique(d.g):
            ix=np.unique(all_i[d.g[all_i]==g])
            if len(ix):origin.append(np.mean([sq[all_i==n].mean(0) for n in ix],axis=0))
        values=np.sqrt(np.mean(origin,axis=0))
        result[str(half)]={"scored_actions":len(targets),"common":float(values[0]),"selected":float(values[1]),
                           "random_mean_rmse":float(values[2:].mean()),"random_at_least_as_good":int((values[2:]<=values[1]).sum()),
                           "random_draws":32}
    return result


if __name__=="__main__":
    root=Path(sys.argv[1])
    res={s:score_panel(load(s),root/n) for s,n in (("CHLA9","chla"),("A673","a673"))}
    (root/"sensors.json").write_text(json.dumps(res,indent=2))
    print(res)
