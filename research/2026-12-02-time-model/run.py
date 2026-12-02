"""Select ten challengers on development groups; score frozen choices in a distinct run."""
import hashlib
import json
import socket
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta
from model import Model,DEFAULT,challenger

ROOT=Path(__file__).resolve().parent
NAMES=("cuomo","jerber")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name,which):
    with np.load(ROOT/f"{name}.npz") as d:
        x=d["mean"].astype(float); n=d["cells" if name=="cuomo" else "counts"]
        ok=np.isfinite(x).all((1,2))&(n>=10).all(1)
        if name=="cuomo":
            ids=d["experiment"]; eligible=ok&(d["split"]=="train"); test=ok&(d["split"]=="test")
            order=sorted(set(ids[eligible]),key=lambda v:hashlib.sha256(v.encode()).digest())
            dev=eligible&np.isin(ids,order[:3]); t=np.arange(4.)
        else:
            ids=d["donor"]; test=ok&(d["unit"]=="pool1")
            eligible=ok&(d["unit"]=="pool10")&~np.isin(ids,ids[test])
            dev=eligible&np.array([hashlib.sha256(v.encode()).digest()[0]<52 for v in ids])
            t=d["days"].astype(float)
        ix=dev if which=="dev" else test
        return x[eligible&~dev],x[ix],ids[ix],t,d["gene"]


def paths(days,limit=None,ends=None):
    return [(i,j) for i in range(len(days)-1) for j in range(i+1,min(len(days),i+1+(limit or len(days))))
            if ends is None or j in ends]


def predict(m,x,t,pairs,cfg,unknown=None,uniform=False):
    result={}
    for i in sorted({i for i,j in pairs}):
        last=max(j for a,j in pairs if a==i)
        sched=t[i:last+1].copy()
        if uniform:
            sched=sched[0]+np.arange(len(sched))*m.h
        pred=m.path(x[:,i],sched,cfg,unknown)
        for j,value in enumerate(pred,i+1):
            result[i,j]=value
    return np.stack([result[p] for p in pairs],axis=1)


def scoring(pred,x,groups,pairs):
    truth=x[:,[j for i,j in pairs]]
    err=np.sqrt(np.mean((pred-truth)**2,axis=2))
    by=np.stack([err[groups==g].mean(0) for g in np.unique(groups)])
    lag=np.array([j-i for i,j in pairs])
    horizons={str(h):float(by[:,lag==h].mean()) for h in sorted(set(lag))}
    return {"macro":float(np.mean(list(horizons.values()))),"horizon":horizons,
            "group_macro":{str(g):float(np.mean([e[lag==h].mean() for h in sorted(set(lag))])) for g,e in zip(np.unique(groups),by)}}


def ridge_predictions(train,x,pairs,lam):
    preds=[]
    for i,j in pairs:
        source=train[:,i];target=train[:,j]
        sd=np.maximum(.05,source.std(0))*np.sqrt(source.shape[1])
        z=(source-source.mean(0))/sd; q=(x[:,i]-source.mean(0))/sd
        weights=np.linalg.solve(z@z.T+lam*np.eye(len(z)),target-target.mean(0))
        preds.append(target.mean(0)+q@z.T@weights)
    return np.stack(preds,axis=1)


def development():
    panels={}; denom={};lambdas={}
    for name in NAMES:
        train,x,g,t,genes=read(name,"dev")
        m=Model(train,t,genes); pairs=paths(t)
        panels[name]=(m,x,g,t,pairs)
        denom[name]=scoring(predict(m,x,t,pairs,DEFAULT),x,g,pairs)["macro"]
        options=[.03,.1,.3,1.,3.]
        lambdas[name]=min(options,key=lambda l:scoring(ridge_predictions(train,x,pairs,l),x,g,pairs)["macro"])
    def evaluate(cfg):
        values={}
        for name,(m,x,g,t,pairs) in panels.items():
            values[name]=scoring(predict(m,x,t,pairs,cfg),x,g,pairs)
        objective=np.mean([values[n]["macro"]/denom[n] for n in NAMES])
        return float(objective),values
    incumbent=DEFAULT.copy();best,_=evaluate(incumbent); rows=[]
    for i in range(1,11):
        proposed=challenger(i,incumbent)
        score,raw=evaluate(proposed)
        accepted=score<best*.998
        rows.append(dict(round=i,parent=incumbent,candidate=proposed,parent_score=best,
                         score=score,raw=raw,accepted=bool(accepted)))
        if accepted:
            incumbent,best=proposed,score
        print(i,round(score,6),accepted,flush=True)
    out={"rows":rows,"incumbent":incumbent,"objective":best,"denominators":denom,"ridge_lambda":lambdas,
         "host":socket.gethostname(),"fit_counts":{n:len(v[0].x) for n,v in panels.items()},
         "protocol_sha256":sha(ROOT/"PROTOCOL.md"),"code_sha256":{f:sha(ROOT/f) for f in ["model.py","run.py","clock_head.py"]}}
    (ROOT/"development.json").write_text(json.dumps(out,indent=2))


def clock_scores(m,x,t,g):
    mu,_,a,b=m.clock(x);cv=lambda s:m.times[0]+(s-.05)*m.span/.9
    low,high=cv(beta.ppf(.1,a,b)),cv(beta.ppf(.9,a,b)); center=cv(mu)
    mid=(m.times[0]+m.times[-1])/2
    def macro(value):return float(np.mean([value[g==group].mean() for group in np.unique(g)]))
    return {"mae_days":macro(abs(center-t)),"midpoint_mae_days":float(np.mean(abs(mid-t))),
        "coverage80":macro((low<=t)&(t<=high)),"width_days":macro(high-low),
        "paired_order":float(np.mean([macro(center[:,i]<center[:,j]) for i,j in paths(t)]))}


def arms(cfg):
    base={**cfg,"reference":True}
    return {"chosen":cfg,"persistence":DEFAULT,"calendar":{**base,"phase":"calendar","integrate":False},
            "rna_phase":{**base,"phase":"rna","integrate":False},"fused":{**base,"phase":"fused","integrate":False},
            "fused_integrated":{**base,"phase":"fused","integrate":True},
            "carry_fused_integrated":{**base,"phase":"fused","integrate":True,"carry":True}}


def test_human(name,dev):
    cfg=dev["incumbent"];train,x,g,t,genes=read(name,"test")
    m=Model(train,t,genes); pairs=paths(t)
    outputs={k:predict(m,x,t,pairs,val) for k,val in arms(cfg).items()}
    outputs["stage_mean"]=np.stack([np.broadcast_to(train[:,j].mean(0),x[:,i].shape) for i,j in pairs],axis=1)
    outputs["direct_ridge"]=ridge_predictions(train,x,pairs,dev["ridge_lambda"][name])
    for a in ["midpoint","rna"]:
        outputs["unknown_"+a]=predict(m,x,t,pairs,{**cfg,"reference":True,"carry":True},a)
    outputs["uniform_duration"]=predict(m,x,t,pairs,cfg,uniform=True)
    scores={k:scoring(v,x,g,pairs) for k,v in outputs.items()}
    np.savez_compressed(ROOT/f"{name}_pred.npz",truth=x[:,[j for i,j in pairs]],group=g,pairs=pairs,**outputs)
    choice={**cfg,"phase":"fused","integrate":True,"carry":True}
    initial=x[:,0]; phase=m.phase(initial,t[0],choice)
    d=t[-1]-t[0]
    direct,_=m.advance(initial,phase,d,choice)
    left,p=m.advance(initial,phase,.37*d,choice); split,_=m.advance(left,p,.63*d,choice)
    zero,_=m.advance(initial,phase,0,choice)
    sentinel=x.copy();sentinel[:,1:]+=123.456
    starts=[(0,j) for j in range(1,len(t))]
    isolation=max(float(abs(predict(m,x,t,starts,c)-predict(m,sentinel,t,starts,c)).max()) for c in arms(cfg).values())
    mh=Model(train,24*t,genes)
    unit=max(float(abs(predict(m,x,t,pairs,c)-predict(mh,x,24*t,pairs,c)).max()) for c in [cfg,choice])
    checks={"zero":float(abs(initial-zero).max()),"compose_carried":float(abs(direct-split).max()),
            "days_to_hours":unit,"future_sentinel":isolation,"shared_rate_per_typical_interval":m.rates(False,False)[0]}
    assert max(checks[k] for k in ("zero","compose_carried","days_to_hours","future_sentinel"))<1e-7
    return {"scores":scores,"clock":clock_scores(m,x,t,g),"checks":checks,"n_test":len(x),"groups":len(set(g))}


def wot(dev):
    result={}; archived={}
    with np.load(ROOT/"wot.npz") as f:
        for c in ["Dox","2i","serum"]:
            arrays=[];times=[]
            for b in ["C1","C2"]:
                idx=np.flatnonzero((f["condition"]==c)&(f["batch"]==b))
                idx=idx[np.argsort(f["days"][idx])]
                arrays.append(f["x"][idx]);times.append(f["days"][idx])
            assert np.array_equal(*times)
            t=times[0];x=arrays[1][None];g=np.array(["C2"]);n=len(t)
            for mode in ["matched","missing","tail"]:
                if mode=="matched":
                    fit=np.arange(n); ends=set(range(1,n))
                elif mode=="missing":
                    fit=np.unique(np.r_[np.arange(0,n,2),n-1]);ends=set(range(n))-set(fit)
                else:
                    fit=np.arange(int(np.ceil(.75*n)));ends=set(range(n))-set(fit)
                m=Model(arrays[0][None,fit],t[fit],f["gene"])
                pairs=paths(t,4,ends)
                methods={k:v for k,v in arms(dev["incumbent"]).items() if k in ["chosen","persistence","calendar","rna_phase","carry_fused_integrated"]}
                out={k:predict(m,x,t,pairs,val) for k,val in methods.items()}
                out["stage_mean"]=np.stack([m.reference(np.array([[t[j]]]),False) for i,j in pairs],axis=1)
                out["uniform_duration"]=predict(m,x,t,pairs,dev["incumbent"],uniform=True)
                out["unknown_rna"]=predict(m,x,t,pairs,{**dev["incumbent"],"carry":True},"rna")
                out["unknown_midpoint"]=predict(m,x,t,pairs,{**dev["incumbent"],"carry":True},"midpoint")
                tag=c+"_"+mode
                archived[tag+"_truth"]=x[:,[j for i,j in pairs]]
                archived[tag+"_pairs"]=pairs
                result[tag]={"fit_days":t[fit].tolist(),"target_days":t[sorted(ends)].tolist(),"hops":len(pairs),
                             "scores":{k:scoring(p,x,g,pairs) for k,p in out.items()}}
                for k,p in out.items(): archived[tag+"_"+k]=p
    np.savez_compressed(ROOT/"wot_pred.npz",**archived)
    return result


def final_test():
    dev=json.loads((ROOT/"development.json").read_text())
    assert dev["protocol_sha256"]==sha(ROOT/"PROTOCOL.md")
    assert all(sha(ROOT/f)==v for f,v in dev["code_sha256"].items())
    results={n:test_human(n,dev) for n in NAMES}
    results["wot"]=wot(dev)
    results["development_sha256"]=sha(ROOT/"development.json")
    results["input_sha256"]={n:sha(ROOT/f"{n}.npz") for n in [*NAMES,"wot"]}
    results["server"]=socket.gethostname()
    (ROOT/"test.json").write_text(json.dumps(results,indent=2))
    print("held-out scores saved",flush=True)


if __name__=="__main__":
    {"development":development,"test":final_test}[sys.argv[1]]()
