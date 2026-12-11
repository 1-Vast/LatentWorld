"""Same-label MLP controls for an open horizon versus a direct horizon."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import sys
import warnings

import numpy as np
import torch
from torch import nn


SEEDS=(17,29,41,53,67)
CHECK=(0,20,60,120)
ROUTES=("open","direct")


def load(p):
    with np.load(p,allow_pickle=False) as z:
        return dict(z)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Linear(66,16)
        self.head=nn.Linear(16,64)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def update(self,x,stage,span):
        z=torch.cat((x,stage.expand_as(x[:,:,:1]),torch.full_like(x[:,:,:1],span/2)),dim=-1)
        return x+self.head(torch.tanh(self.hidden(z)))

    def forward(self,b,route):
        a,p,ref,phase=b["residual"],b["p"],b["ref"],b["phase"]
        mid=self.update(a,phase,1)
        if route=="open":
            end=self.update(mid,phase+1/(len(ref)-1),1)
        else:
            end=self.update(a,phase,2)
        return ((mid+ref[1:-1])*p).sum(1),((end+ref[2:])*p).sum(1)


def batch(q,model):
    ref=model["reference"]
    x=q["x0"]
    t=lambda a:torch.tensor(a,dtype=torch.float32)
    _,ind,count=np.unique(q["groups"],return_counts=True,return_inverse=True)
    w=1/count[ind]
    return dict(residual=t(x[:,None]-ref[None,:-2]),p=t(posterior(model,x)[:,:,None]),
                ref=t(ref),phase=t(np.arange(len(ref)-2).reshape(1,-1,1)/(len(ref)-1)),
                y=t(q["y"]),mid=t(q["middle"]),w=t(w/w.sum()))


def rmse(b,pred):
    return float((torch.sqrt((pred-b["y"]).square().mean(-1))*b["w"]).sum())


def develop(args,key,old,out,panel):
    lock=json.loads((old/"freeze.json").read_text(encoding="utf-8"))
    tr=np.isin(panel["ids"],lock["roles"]["train"])
    if set(panel["ids"][tr])!=set(lock["roles"]["train"]):
        raise ValueError("Parent identity mismatch")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        x,_,halves,genes=features(panel,tr,old/"freeze.json")
    assert genes.tolist()==lock["features"]
    train_data=query(panel,tr,x,halves)
    dev_data=load(old/"dev.npz")
    assert not (set(train_data["donors"]) & set(dev_data["donors"]))
    base=load(old/"open_model.npz")
    train,dev=batch(train_data,base),batch(dev_data,base)
    results={}
    frozen={}
    n_params=0
    for seed in SEEDS:
        for route in ROUTES:
            torch.manual_seed(seed)
            model=Model()
            n_params=sum(v.numel() for v in model.parameters())
            opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
            best=float("inf")
            selected=None
            curve={}
            for step in range(max(CHECK)+1):
                if step in CHECK:
                    with torch.no_grad():
                        err=rmse(dev,model(dev,route)[1])
                    curve[str(step)]=err
                    if err<best-1e-12:
                        best,selected=err,step
                        params={n:v.detach().numpy().copy() for n,v in model.state_dict().items()}
                if step==max(CHECK):
                    break
                m,end=model(train,route)
                loss=(.5*((m-train["mid"]).square().mean(-1)
                          +(end-train["y"]).square().mean(-1))*train["w"]).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            tag=f"{route}_{seed}"
            results[tag]=dict(selected=selected,dev=curve)
            frozen.update({tag+"_"+n:v for n,v in params.items()})
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"weights.npz",**frozen)
    write(out/"select.json",dict(runs=results,train=lock["roles"]["train"],dev=lock["roles"]["dev"],
                                 test=lock["roles"]["test"],weights=sha(out/"weights.npz"),
                                 n_params=n_params,batch=len(train_data["ids"]),old_fold=sha(old/"freeze.json")))


def evaluate(args,key,old,out):
    meta=json.loads((out/"select.json").read_text())
    assert meta["weights"]==sha(out/"weights.npz") and meta["old_fold"]==sha(old/"freeze.json")
    params=load(out/"weights.npz")
    test=load(old/"test.npz")
    assert set(test["ids"])==set(meta["test"])
    base=load(old/"open_model.npz")
    b=batch(test,base)
    result={k:test[k] for k in ("ids","donors","x0","middle","y","stage","ridge")}
    result["linear_open"]=load(args.linear/key/old.name/"held.npz")["open"]
    with torch.no_grad():
        for route in ROUTES:
            states,ends=[],[]
            for seed in SEEDS:
                model=Model()
                model.load_state_dict({n:torch.from_numpy(params[f"{route}_{seed}_"+n]) for n in model.state_dict()})
                s,e=model(b,route)
                states.append(s.numpy())
                ends.append(e.numpy())
            result[route]=np.stack(ends)
            result[route+"_middle"]=np.stack(states)
    np.savez_compressed(out/"held.npz",**result)
    y=test["y"]
    score=lambda a:np.sqrt(np.mean((a-y)**2,axis=-1)).mean(-1)
    metrics={k:float(score(result[k])) for k in ("ridge","linear_open")}
    for route in ROUTES:
        err=score(result[route])
        metrics[route]=float(err.mean())
        metrics[route+"_ensemble"]=float(score(result[route].mean(0)))
        for seed,r in zip(SEEDS,err):
            metrics[f"{route}_{seed}"]=float(r)
    return metrics,test["donors"].tolist()


def summarize(folds,donors):
    avg={n:float(np.mean([a[n] for a in folds.values()])) for n in next(iter(folds.values()))}
    comps=dependence(donors)
    ids=np.random.default_rng(50371).integers(0,len(comps),size=(10000,len(comps)))
    compare={}
    for baseline in ("direct","ridge","linear_open"):
        delta={k:x["open"]-x[baseline] for k,x in folds.items()}
        nums=np.array([sum(delta[k] for k in c) for c in comps])
        den=np.array([len(c) for c in comps])
        b=(nums[ids].sum(1)/den[ids].sum(1))
        compare[baseline]=dict(open_minus=float(np.mean(list(delta.values()))),wins=sum(x<0 for x in delta.values()),
                               cluster_interval=np.quantile(b,[.025,.975]).tolist())
    return dict(averages=avg,open_minus=compare,folds=folds,clusters=comps)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["develop","evaluate"])
    for name in ("previous","source","runs","linear","out","core"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    sys.path[:0]=[str(args.previous),str(args.core)]
    from experiment import load_panel,features,query
    from increment import posterior
    from study import dependence
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    lockpath=args.out/"before-test.json"
    lock_inputs={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name("PROTOCOL.md"),args.core/"study.py")}
    if args.phase=="evaluate":
        gate=json.loads(lockpath.read_text())
        assert gate["scripts"]==lock_inputs
    outcome={}
    selections={}
    for name in ("cuomo","muscle_strict"):
        folds,donors={},{}
        if args.phase=="develop":
            panel=load_panel(args.source/(name+".npz"),name=="cuomo")
        for old in sorted((args.runs/name).iterdir()):
            if not old.is_dir():
                continue
            out=args.out/name/old.name
            idx=name+"/"+old.name
            if args.phase=="develop":
                develop(args,name,old,out,panel)
                selections[idx]=sha(out/"select.json")
            else:
                assert sha(out/"select.json")==gate["selections"][idx]
                folds[old.name],donors[old.name]=evaluate(args,name,old,out)
            print(args.phase,idx,round(time.monotonic()-start,1),flush=True)
        if args.phase=="evaluate":
            outcome[name]=summarize(folds,donors)
    if args.phase=="develop":
        assert len(selections)==18
        write(lockpath,dict(selections=selections,scripts=lock_inputs,torch=torch.__version__,
                            device="CPU",seeds=SEEDS,elapsed_seconds=time.monotonic()-start))
    else:
        write(args.out/"scores.json",outcome)
