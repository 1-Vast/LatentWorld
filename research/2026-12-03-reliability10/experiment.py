"""Train or score reliability-weighted transitions on physically replicated population series."""
import argparse
from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from reliability import Config, ROUNDS, fit, group_weights, quality, reliability


def save(file,obj):
    file.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def split_masks(study,a):
    ids=a["ids"]; x=a["x"]
    obs=np.isfinite(x[:,:,0]); complete=obs.all(1)
    triple=np.any(obs[:,:-2]&obs[:,1:-1]&obs[:,2:],axis=1)
    group=a["culture_ids"] if study=="cuomo" else a["groups"]
    if study=="cuomo":
        donor=a["donor_ids"]
        fresh=np.isin(group,["expt_21","expt_34","expt_37"])
        development=np.isin(group,["expt_43","expt_44","expt_45"])
        test=fresh&triple
        dev=development&complete&~np.isin(donor,donor[fresh])
        train=~(fresh|development)&complete&~np.isin(donor,donor[fresh|development])
        parts=[("fresh",train,dev,test)]
    else:
        pool=sorted(set(group),key=lambda g:hashlib.sha256(("repeat/"+str(g)).encode()).digest())
        assert len(pool)>=4
        parts=[]
        for i,g in enumerate(pool):
            other=pool[(i+1)%len(pool)]
            parts.append((f"fold{i}",~np.isin(group,[g,other])&complete,(group==other)&complete,(group==g)&triple))
    for _,tr,dv,te in parts:
        for left,right in ((tr,dv),(tr,te),(dv,te)):
            assert not set(group[left])&set(group[right])
            if study=="cuomo":assert not set(donor[left])&set(donor[right])
        assert min(tr.sum(),dv.sum(),te.sum())>0
    return group,parts


def features(a,tr,study,panel,previous):
    allgenes=a["genes"]; raw=a["x"]
    if study=="cuomo":
        with np.load(previous/"weights.npz") as f: genes=f["genes"]
        index={v:i for i,v in enumerate(allgenes)}
        pos=np.array([index[g] for g in genes])
    else:
        x=raw[tr]
        eligible=np.flatnonzero((x.mean((0,1))>=np.median(x.mean((0,1)))) & (x.var((0,1))>1e-10))
        if panel=="hash":
            pos=sorted(eligible,key=lambda i:hashlib.sha256(str(allgenes[i]).encode()).digest())[:64]
        else:pos=eligible[np.argsort(-x.mean(0).var(0)[eligible],kind="stable")[:64]]
        genes=allgenes[pos]
    assert len(genes)==64
    x=raw[:,:,pos].astype(float)
    rep=a["rep"][:,:,:,pos].astype(float)
    avg=x.mean(-1,keepdims=True); sd=x.std(-1,keepdims=True).clip(1e-8)
    return (x-avg)/sd,(rep-avg[:,:,None])/sd[:,:,None],genes


def query(x,group,ids,rep):
    obs=np.isfinite(x[:,:,0]); i,s=np.where(obs[:,:-2]&obs[:,1:-1]&obs[:,2:])
    return dict(x0=x[i,s],middle=x[i,s+1],y=x[i,s+2],stage=s,groups=group[i],ids=ids[i],
                mid_count=np.isfinite(rep[i,s+1,:,0]).sum(-1))


def scores(pred,q):
    e=np.sqrt(np.mean((pred-q["y"])**2,axis=1))
    by={g:float(e[q["groups"]==g].mean()) for g in np.unique(q["groups"])}
    return float(np.mean(list(by.values()))),by


def ridge_candidates(base,x,rep,groups):
    residual=x-base.a["reference"]; x0=residual[:,:-2].reshape(-1,64)
    target=residual[:,2:].reshape(x0.shape)
    w=np.repeat(group_weights(groups),x.shape[1]-2)
    info=reliability(x,rep,groups)
    rho=quality(info,Config(individual=.5),"correct")[:,:-1]
    # Additional full-dimensional comparator can see actual training midpoint repeat precision.
    rel=.25+.75*rho.mean(-1).ravel()
    result={}
    for name,weights in (("ridge",w),("weighted_ridge",w*rel)):
        weights=weights/weights.sum()
        S=x0.T@(weights[:,None]*x0)
        maps=[]
        for carry in (.5,1.):
            for penalty in (.01,.08,.4,2.,10.):
                maps.append(carry*np.eye(64)+np.linalg.solve(S+penalty*np.trace(S)*np.eye(64),
                            x0.T@(weights[:,None]*(target-carry*x0))))
        result[name]=maps
    return result


def ridge_pred(base,x,M):
    prob,_=base.initial_state(x,base.a["genes"])
    ref=base.a["reference"]
    return np.einsum("ns,nsg->ng",prob,ref[2:]+(x[:,None]-ref[None,:-2])@M)


def program(args):
    sys.path[:0]=[str(args.core.resolve()),str(args.previous.resolve()),str(args.horizon.resolve())]
    from model import Config as Basis, fit as encode
    from src.world.physical_time import StageClock
    from transition import TimeMaps, Settings, learn
    torch.set_num_threads(1)
    with np.load(args.panel,allow_pickle=False) as f:
        a={k:f[k] for k in ("x","rep","ids","groups","genes","times")}
        if args.study=="cuomo":a.update({k:f[k] for k in ("culture_ids","donor_ids")})
    assert len(set(a["ids"]))==len(a["ids"]) and np.all(np.diff(a["times"])==24)
    group,parts=split_masks(args.study,a)
    for fold,tr,dv,te in parts:
        out=args.out/args.study/fold
        out.mkdir(parents=True,exist_ok=True)
        x,rep,genes=features(a,tr,args.study,args.features,args.previous)
        xt,rt,g=x[tr],rep[tr],group[tr]
        clock=StageClock.fit(xt,a["times"],feature_names=list(genes),condition_id=args.study)
        base=encode(xt,g,genes,Basis(rank=15,tail=.85,carry=.86,radius=.7),clock)
        parent=learn(base,xt,g,Settings(shared=.7,balance=.5,nonlinear=True))
        @lru_cache(maxsize=None)
        def trained(cfg,mode="correct"):
            return fit(parent,base,xt,rt,g,cfg,TimeMaps,mode=mode)
        ridge=ridge_candidates(base,xt,rt,g)
        roles={k:a["ids"][mask].tolist() for k,mask in (("train",tr),("dev",dv),("test",te))}
        if args.phase=="develop":
            q=query(x[dv],group[dv],a["ids"][dv],rep[dv])
            settings={}; trace={}
            for route in ("open","direct"):
                keep=Config();inc=trained(keep)[0].forecast(q["x0"],route)
                q[route+"_start"]=inc
                trace[route]=[]
                for i,(field,value) in enumerate(ROUNDS,1):
                    nxt=replace(keep,**{field:value})
                    # A change to how reliability is estimated needs an active reliability term.
                    if field in ("individual","pool","floor") and nxt.strength==0:
                        nxt=replace(nxt,strength=.75)
                    pred=trained(nxt)[0].forecast(q["x0"],route)
                    before=scores(inc,q)[0]; after=scores(pred,q)[0]
                    take=bool(after<before-1e-12)
                    trace[route].append(dict(round=i,field=field,before=before,candidate=after,accepted=take,
                        change=float(np.max(abs(pred-inc))),proposed=asdict(nxt)))
                    q[f"{route}_r{i:02d}"]=pred
                    if take:keep,inc=nxt,pred
                settings[route]=asdict(keep);q[route]=inc
            best={k:int(np.argmin([scores(ridge_pred(base,q["x0"],m),q)[0] for m in family]))
                  for k,family in ridge.items()}
            save(out/"freeze.json",dict(roles=roles,features=genes.tolist(),settings=settings,dev_trace=trace,ridge=best))
            np.savez_compressed(out/"dev.npz",**q)
        else:
            lock=json.loads((out/"freeze.json").read_text())
            assert lock["roles"]==roles and lock["features"]==genes.tolist()
            q=query(x[te],group[te],a["ids"][te],rep[te])
            src=q["x0"]; oc=Config(**lock["settings"]["open"]);dc=Config(**lock["settings"]["direct"])
            op,info,rho=trained(oc);di=trained(dc)[0]
            prob,states=base.initial_state(src,genes);q["p"]=prob
            q["prev_open"]=parent.forecast(src,"open");q["prev_direct"]=parent.forecast(src,"direct")
            q["start"]=trained(Config())[0].forecast(src,"open")
            q["open"]=op.forecast(src,"open");q["direct"]=di.forecast(src,"direct")
            q["same_direct"]=op.forecast(src,"direct")
            for name,mode in (("plain","plain"),("shuffled","shuffled"),("precision","precision")):
                arm=trained(oc,mode)[0]
                q[name]=arm.forecast(src,"open");q[name+"_direct"]=arm.forecast(src,"direct")
            # Keep a common nonzero weight in every fold, including those that rejected weighting.
            fixed=replace(oc,strength=.75,individual=.55,pool=.55,gate=.35)
            for mode in ("correct","plain","shuffled","precision"):
                arm=trained(fixed,mode)[0]
                q["fixed_"+mode]=arm.forecast(src,"open")
                q["fixed_"+mode+"_direct"]=arm.forecast(src,"direct")
            for mode in ("uniform","restart","oracle","sham","no_bias"):
                q[mode]=op.forecast(src,mode,actual=q["stage"],middle=q["middle"])
            for name,idx in lock["ridge"].items():q[name]=ridge_pred(base,src,ridge[name][idx])
            q["reference"]=prob@base.a["reference"][2:];q["persistence"]=src.copy()
            np.savez_compressed(out/"results.npz",genes=genes,**q)
            np.savez_compressed(out/"noise.npz",rho=rho,**info)
            base.save(out/"base.npz")
            for name,model in (("open",op),("direct",di)):
                np.savez_compressed(out/(name+".npz"),map1=model.maps[1],map2=model.maps[2],
                                    bend1=model.bend[1],bend2=model.bend[2],scale=model.scale)
            meta={"x0","middle","y","stage","groups","ids","mid_count","p"}
            save(out/"metrics.json",{k:dict(zip(("macro","groups"),scores(v,q))) for k,v in q.items() if k not in meta})
        print(args.study,fold,args.phase,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=("develop","evaluate"))
    ap.add_argument("--study",required=True);ap.add_argument("--features",choices=("temporal","hash"),default="temporal")
    for k in ("core","previous","horizon","panel","out"):ap.add_argument("--"+k,type=Path,required=True)
    program(ap.parse_args())
