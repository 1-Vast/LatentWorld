"""Ten development-only interventions and a separately invoked frozen evaluation."""
import argparse
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from transition import learn, ROUNDS, Settings


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def order(values, prefix):
    return sorted(values,key=lambda k:hashlib.sha256(f"{prefix}/{k}".encode()).digest())


def read(args):
    with np.load(args.panel,allow_pickle=False) as panel:
        if args.study == "cuomo":
            x,g,split = (panel["Cuomo_"+k] for k in ("x","group","split"))
            donor=panel["Cuomo_donor"]
            roles=("train","dev","test")
            for i,role in enumerate(roles):
                for other in roles[:i]:
                    assert not set(donor[split==role]) & set(donor[split==other])
                    assert not set(g[split==role]) & set(g[split==other])
            genes=np.load(args.previous/"weights.npz",allow_pickle=False)["genes"]
            return x.astype(float), g, genes, [split]
        x,g,ids,genes,times=(panel[k] for k in ("x","groups","ids","genes","times"))
    assert len(ids)==len(set(ids)) and np.array_equal(np.diff(times),np.full(len(times)-1,24))
    assert x.shape==(len(g),len(times),len(genes)) and len(set(genes))==len(genes)
    assert np.isfinite(x).all()
    pool=order(set(g),"outer/"+args.study)
    if len(pool)<6: raise ValueError("Fewer than six independent groups")
    folds=[]
    for i in range(3):
        test=pool[i::3]
        remain=order(set(pool)-set(test),"development/"+args.study+str(i))
        dev=remain[:max(1,round(len(remain)/4))]
        folds.append(np.where(np.isin(g,test),"test",np.where(np.isin(g,dev),"dev","train")))
    return x,g,genes,folds


def panel_features(raw, genes, train, selection):
    tr=raw[train].astype(float)
    average=tr.mean((0,1))
    eligible=np.flatnonzero((average>=np.median(average)) & (np.var(tr,axis=(0,1))>1e-9))
    if selection=="temporal":
        variance=tr.mean(0).var(0)
        chosen=eligible[np.argsort(-variance[eligible],kind="stable")[:64]]
    else:
        chosen=sorted(eligible,key=lambda i:hashlib.sha256(str(genes[i]).encode()).digest())[:64]
    assert len(chosen)==64
    x=raw[:,:,chosen].astype(float)
    return (x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1e-8),genes[chosen]


def queries(x,group):
    n,steps,_=x.shape
    def flat(v):return v.reshape(-1,v.shape[-1])
    return dict(origin=flat(x[:,:-2]),middle=flat(x[:,1:-1]),truth=flat(x[:,2:]),
                groups=np.repeat(group,steps-2),actual=np.tile(np.arange(steps-2),n))


def metric(pred,q):
    rows=np.sqrt(np.mean((pred-q["truth"])**2,axis=1))
    by={g:float(rows[q["groups"]==g].mean()) for g in np.unique(q["groups"])}
    return {"macro":float(np.mean(list(by.values()))),"by_group":by}


def general_ridge(base,x,groups):
    # Pooled full-gene residual regression with a scalar persistence prior. Both dates are known in training.
    center=base.a["reference"]
    z=x-center
    xx=z[:,:-2].reshape(-1,x.shape[-1])
    yy=z[:,2:].reshape(xx.shape)
    weight=np.repeat([1/np.sum(groups==v) for v in groups],x.shape[1]-2)
    weight/=weight.sum()
    cov=xx.T@(weight[:,None]*xx)
    maps=[]
    for carry in (0.5,1.):
        for reg in (.01,.08,.4,2.,10.):
            maps.append(carry*np.eye(x.shape[-1])+np.linalg.solve(cov+reg*np.trace(cov)*np.eye(len(cov)),
                          xx.T@(weight[:,None]*(yy-carry*xx))))
    return maps


def direct_ridge(base,q,matrix):
    p,z=base.initial_state(q["origin"],base.a["genes"])
    pred=np.stack([base.a["reference"][s+2]+(q["origin"]-base.a["reference"][s])@matrix
                   for s in range(len(z))],axis=1)
    return np.einsum("ns,nsg->ng",p,pred)


def forecast_set(q,base,trained,direct,root,ridge_map):
    x=q["origin"]
    prob,_=base.initial_state(x,base.a["genes"])
    q["posterior"]=prob
    q.update(open=trained.forecast(x,"open"),direct=direct.forecast(x,"direct"),
             same_direct=trained.forecast(x,"direct"),root_open=root.forecast(x,"open"),
             root_direct=root.forecast(x,"direct"),persistence=x.copy(),
             reference=prob@base.a["reference"][2:],ridge=direct_ridge(base,q,ridge_map))
    for mode in ("restart","oracle","uniform","sham","no_bias"):
        q[mode]=trained.forecast(x,mode,actual=q["actual"],middle=q["middle"])


def run(args):
    sys.path.insert(0,str(args.previous.resolve()))
    sys.path.insert(0,str(args.core.resolve()))
    from model import Config, fit
    from src.world.physical_time import StageClock
    torch.set_num_threads(1)
    raw,groups,all_genes,folds=read(args)
    for fold,role in enumerate(folds):
        train=role=="train"
        x,genes=(raw,all_genes) if args.study=="cuomo" else panel_features(raw,all_genes,train,args.features)
        tr=x[train]; gg=groups[train]
        out=args.out/f"fold{fold}";out.mkdir(parents=True,exist_ok=True)
        clock=StageClock.fit(tr,np.arange(x.shape[1])*24,feature_names=genes.tolist(),condition_id=args.study)
        base=fit(tr,gg,genes,Config(rank=15,tail=.85,carry=.86,radius=.7),clock)
        @lru_cache(maxsize=None)
        def model(cfg):return learn(base,tr,gg,cfg)
        root=model(Settings())
        ridge_maps=general_ridge(base,tr,gg)
        q=queries(x[role=="dev"],groups[role=="dev"])
        if args.operation=="develop":
            trace,configs={},{}
            for route in ("open","direct"):
                keep=Settings()
                incumbent=root.forecast(q["origin"],route)
                trace[route]=[]
                for i,(field,value) in enumerate(ROUNDS,1):
                    candidate=replace(keep,**{field:value})
                    pred=model(candidate).forecast(q["origin"],route)
                    before=metric(incumbent,q)["macro"]; score=metric(pred,q)["macro"]
                    activity=float(np.max(abs(incumbent-pred)))
                    q[f"{route}_r{i:02d}"]=pred
                    trace[route].append(dict(iteration=i,field=field,value=value,before=before,
                                             candidate=score,accepted=score<before,max_prediction_change=activity))
                    if score<before:keep,incumbent=candidate,pred
                configs[route]=asdict(keep)
            ridge=int(np.argmin([metric(direct_ridge(base,q,m),q)["macro"] for m in ridge_maps]))
            result={"settings":configs,"ridge":ridge,"features":genes.tolist(),
                    "roles":{part:sorted(set(groups[role==part])) for part in ("train","dev","test")}}
            forecast_set(q,base,model(Settings(**configs["open"])),model(Settings(**configs["direct"])),
                         root,ridge_maps[ridge])
            dump(out/"trace.json",trace)
            dump(out/"frozen.json",result)
            np.savez_compressed(out/"dev.npz",**q)
        else:
            locked=json.loads((out/"frozen.json").read_text())
            assert locked["features"]==genes.tolist() and locked["roles"]=={
                part:sorted(set(groups[role==part])) for part in ("train","dev","test")}
            a,b=[Settings(**locked["settings"][k]) for k in ("open","direct")]
            q=queries(x[role=="test"],groups[role=="test"])
            forecast_set(q,base,model(a),model(b),root,ridge_maps[locked["ridge"]])
            if args.study=="cuomo":
                from model import World
                historical=World.load(args.previous/"direct-weights.npz")
                q["previous_tuned_direct"]=historical.rollout(q["origin"],genes,(48.,))[0][:,-1]
            # Factorial held diagnostic at constant remaining configuration, with matched optimization.
            for tag,fw,cw in (("neither",0.,0.),("future",.6,0.),("agreement",0.,.45),("both",.6,.45)):
                diag=model(replace(a,refit=True,future=fw,agreement=cw))
                for route in ("open","direct"):
                    q[tag+"_"+route]=diag.forecast(q["origin"],route)
            prob, states=base.initial_state(q["origin"],genes)
            first=tuple(model(a).step(st,1) for st in states)
            q24=base.readout(first,prob)
            mid_metric=metric(q24,{**q,"truth":q["middle"]})
            excluded={"truth","middle","origin","actual","groups","posterior"}
            scores={k:metric(v,q) for k,v in q.items() if k not in excluded}
            dump(out/"details.json",{"features":genes.tolist(),"midpoint_rmse":mid_metric,"metrics":scores})
            np.savez_compressed(out/"test.npz",**q)
            np.savez_compressed(out/"midpoint.npz",predicted=q24)
            base.save(out/"base.npz")
            for key,trained in (("open",model(a)),("direct",model(b))):
                np.savez_compressed(out/(key+".npz"),map1=trained.maps[1],map2=trained.maps[2],
                                    bend1=trained.bend[1],bend2=trained.bend[2],scale=trained.scale)
        print(args.study,args.features,fold,args.operation,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("operation",choices=("develop","evaluate"))
    ap.add_argument("--study",required=True)
    for key in ("panel","previous","core","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--features",choices=("temporal","hash"),default="temporal")
    run(ap.parse_args())
