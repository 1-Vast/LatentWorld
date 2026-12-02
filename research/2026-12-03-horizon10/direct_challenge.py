"""Give a one-call predictor ten dedicated development changes; run AFTER the main freeze."""
import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
from study import dump, read, panel_features, queries, metric


@dataclass(frozen=True)
class Direct:
    reg:float=.15
    carry:float=.86**2
    pair_mix:float=0.
    local:float=0.
    diagonal:float=0.
    outside:float=1.
    radius:float=0.
    gain:float=1.

TRIALS=(("reg",.04),("carry",.99),("pair_mix",.30),("local",.22),("reg",.8),
        ("diagonal",.4),("outside",.75),("radius",.65),("carry",.55),("gain",.82))


def stats(x,groups,reference,h):
    residual=x-reference
    a,b=residual[:,:-h],residual[:,h:]
    w=np.array([1/np.sum(groups==g) for g in groups]);w/=w.sum()
    return np.einsum("n,nsi,nsj->sij",w,a,a),np.einsum("n,nsi,nsj->sij",w,a,b)


def regression(S,V,carry,reg):
    identity=np.eye(S.shape[-1])
    strength=np.maximum(1e-12,reg*np.trace(S,axis1=-2,axis2=-1))[...,None,None]
    return carry*identity+np.linalg.solve(S+strength*identity,V-carry*S)


def predict(base, prepared, q, c):
    matrices={}
    for h,(cov,cross) in prepared.items():
        carry=c.carry**(h/2)
        pooled=regression(cov.mean(0),cross.mean(0),carry,c.reg)
        local=regression(cov,cross,carry,c.reg)
        matrices[h]=(1-c.local)*pooled+c.local*local
    M=(1-c.pair_mix)*matrices[2]+c.pair_mix*(matrices[1][:-1]@matrices[1][1:])
    I=np.eye(M.shape[-1])
    M=(1-c.diagonal)*M+c.diagonal*I*np.diagonal(M,axis1=1,axis2=2)[:,None,:]
    Q=I-base.a["basis"]@base.a["basis"].T
    M=M-(1-c.outside)*(Q@(M-c.carry*I)@Q)
    prob,states=base.initial_state(q["origin"],base.a["genes"])
    ref=base.a["reference"]
    # One matrix call per possible starting age. There is no generated middle state at inference.
    candidates=ref[2:]+c.gain*np.einsum("nsg,sgv->nsv",q["origin"][:,None]-ref[None,:-2],M)
    if c.radius:
        centered=candidates-candidates.mean(-1,keepdims=True)
        candidates=(1-c.radius)*candidates+c.radius*centered/centered.std(-1,keepdims=True).clip(1e-8)
    return np.einsum("ns,nsg->ng",prob,candidates)


def run(args):
    sys.path.insert(0,str(args.previous.resolve()))
    from model import World
    out={}
    for study in sorted(args.runs.iterdir()):
        panel=args.cuomo if study.name=="cuomo" else args.source/(study.name+".npz")
        raw,g,genes,folds=read(SimpleNamespace(study=study.name,panel=panel,previous=args.previous))
        for feature in sorted(study.iterdir()):
            reference={}
            for i,role in enumerate(folds):
                folder=feature/f"fold{i}"
                train=role=="train"
                x=raw if study.name=="cuomo" else panel_features(raw,genes,train,feature.name)[0]
                base=World.load(folder/"base.npz")
                stat={h:stats(x[train],g[train],base.a["reference"],h) for h in (1,2)}
                freeze=folder/"direct-challenge.json"
                if args.mode=="develop":
                    dev=queries(x[role=="dev"],g[role=="dev"])
                    cfg=Direct(); kept=predict(base,stat,dev,cfg); trace=[]
                    for field,val in TRIALS:
                        candidate=replace(cfg,**{field:val}); new=predict(base,stat,dev,candidate)
                        before=metric(kept,dev)["macro"]; after=metric(new,dev)["macro"]
                        activity=float(np.abs(new-kept).max())
                        if activity<1e-10:raise AssertionError((study,feature,i,field,activity))
                        trace.append(dict(field=field,before=before,candidate=after,accepted=after<before,activity=activity))
                        if after<before:cfg,kept=candidate,new
                    dump(freeze,dict(config=asdict(cfg),trace=trace))
                else:
                    f=json.loads(freeze.read_text()); cfg=Direct(**f["config"])
                    with np.load(folder/"test.npz") as data:q={k:data[k] for k in data}
                    pred=predict(base,stat,q,cfg)
                    by=metric(pred,q)["by_group"]; op=metric(q["open"],q)["by_group"]
                    assert not reference.keys() & by.keys()
                    reference.update({k:{"direct":v,"open":op[k]} for k,v in by.items()})
                    np.savez_compressed(folder/"direct-challenge.npz",prediction=pred)
                out[str(folder.relative_to(args.runs))]=json.loads(freeze.read_text())
            if args.mode=="score":
                a=np.array([v["open"]-v["direct"] for v in reference.values()])
                rng=np.random.default_rng(666)
                ci=np.quantile(a[rng.integers(len(a),size=(10000,len(a)))].mean(1),[.025,.975])
                out[str(feature.relative_to(args.runs))]=dict(by_group=reference,direct=float(np.mean([v["direct"] for v in reference.values()])),
                     open_minus_direct=float(a.mean()),ci=ci.tolist(),wins=int(np.sum(a<0)))
    dump(args.out,out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("develop","score"))
    for key in ("runs","source","cuomo","previous","out"):ap.add_argument("--"+key,type=Path,required=True)
    run(ap.parse_args())
