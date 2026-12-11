"""Separate observed history, predicted history and actual arm responses in tracked ERK."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


CUT = 23
START = CUT-4
DAYS = ("1","2","3")
MODELS = ("level","slope","nonlinear","memory","shared_memory","nonlinear_memory","instant_cubic")


def load(panel, view):
    with np.load(panel,allow_pickle=False) as f:
        y = f["y"]
        idx = np.arange(5) if view=="all" else np.array([0,2,4] if view=="A" else [1,3])
        blocks = np.stack([np.mean(y[:,t+idx],axis=1) for t in range(29,189,5)],axis=1)
        actual = np.stack([np.mean(y[:,t:t+5],axis=1) for t in range(149,189,5)],axis=1)
        day, well, arm = (f[k].astype(str) for k in ("plate","well","arm"))
        good = np.isfinite(blocks).all(1)&np.isfinite(actual).all(1)
        if len(blocks.shape)!=2 or blocks.shape[1]!=32:
            raise ValueError("Unexpected block coverage")
        return [dict(day=d,well=w,arm=int(a=="inhibit"),x=blocks[use],target=actual[use],
                     row=f["source_row"][use],raw=int(same.sum()))
                for d,w,a in np.unique(np.column_stack([day,well,arm]),axis=0)
                for same in [(day==d)&(well==w)&(arm==a)] for use in [same&good]]


def states(blocks, decay):
    memory = blocks[:,0].copy()
    out = np.empty((*blocks.shape,3))
    out[:,0] = np.column_stack([memory,memory,memory])
    for t in range(1,blocks.shape[1]):
        current = blocks[:,t]
        memory = decay*memory+(1-decay)*current
        out[:,t] = np.column_stack([current,blocks[:,t-1],memory])
    return out


def design(state, arm, model):
    x,s,m = state.T
    a = np.broadcast_to(arm,len(x))
    base = np.column_stack([np.ones(len(x)),a,x,x*a])
    if model=="level":
        return base
    speed=x-s
    base=np.column_stack([base,speed,a*speed])
    if model=="slope":
        return base
    bounded=np.clip(x,-3,3)
    if model in ("nonlinear","nonlinear_memory","instant_cubic"):
        base=np.column_stack([base,bounded**2,a*bounded**2])
    if model=="nonlinear":
        return base
    if model=="instant_cubic":
        return np.column_stack([base,bounded**3,a*bounded**3])
    history=m-x
    if model=="shared_memory":
        return np.column_stack([base,history])
    if model in ("memory","nonlinear_memory"):
        return np.column_stack([base,history,a*history])
    raise ValueError(model)


def fit(x,y,w):
    penalty=.003*np.ones(x.shape[1])
    penalty[0]=0
    return np.linalg.solve(x.T@(w[:,None]*x)+np.diag(penalty),
                           x.T@(w.reshape((-1,)+(1,)*(y.ndim-1))*y))


def combine(rows,decay,mode):
    x,y,a,weights = [],[],[],[]
    groups = sorted({r["day"] for r in rows})
    for row in rows:
        h=states(row["x"],decay)
        arms=sum(r["day"]==row["day"] and r["arm"]==row["arm"] for r in rows)
        mass=1/(len(groups)*2*arms)
        if mode=="steps":
            before=h[:,START:CUT].reshape(-1,3)
            after=h[:,CUT:CUT+4].reshape(-1,3)
            for data,label,action in ((before,row["x"][:,START+1:CUT+1].ravel(),0),
                                     (after,row["x"][:,CUT+1:CUT+5].ravel(),row["arm"])):
                x.append(data)
                y.append(label)
                a.append(np.full(len(data),action))
                weights.append(np.full(len(data),mass/(2*len(data))))
        else:
            data=h[:,CUT]
            x.append(data)
            y.append(row["target"])
            a.append(np.full(len(data),row["arm"]))
            weights.append(np.full(len(data),mass/len(data)))
    return tuple(np.concatenate(k) for k in (x,y,a,weights))


def step(z,a,model,beta,decay):
    y=design(z,a,model)@beta
    assert np.isfinite(y).all()
    return np.column_stack([y,z[:,0],decay*z[:,2]+(1-decay)*y])


def rollout(z,a,model,beta,decay,n):
    reads=[]
    for _ in range(n):
        z=step(z,a,model,beta,decay)
        reads.append(z[:,0])
    return z,np.stack(reads,axis=1)


def shuffle(state):
    # Adjacent sorted cells share cut-height and short-slope ranges.
    x,p,m=state.T
    group=np.minimum(np.searchsorted(np.quantile(x,[.2,.4,.6,.8]),x),4)
    altered=state.copy()
    for k in np.unique(group):
        idx=np.flatnonzero(group==k)
        idx=idx[np.argsort((x-p)[idx],kind="stable")]
        for off in range(0,len(idx),8):
            batch=idx[off:off+8]
            altered[batch,2]=x[batch]+np.roll((m-x)[batch],1)
    return altered


def within_well(pred,label):
    raw=np.mean((pred-label)**2,axis=0)
    d=pred-pred.mean(0)-label+label.mean(0)
    return raw,np.mean(d*d,axis=0)


def metrics(pairs,models):
    scores={}
    labels={a:np.mean([r["truth"].mean(0) for r in pairs if r["arm"]==a],axis=0) for a in (0,1)}
    for name in models:
        own=[(r["arm"],*within_well(r[name][r["arm"]],r["truth"])) for r in pairs]
        raw,centered=(np.mean([np.mean([r[k] for r in own if r[0]==a],axis=0) for a in (0,1)],axis=0)
                      for k in (1,2))
        branches=[np.mean([np.mean([r[name][a].mean(0) for r in pairs if r["arm"]==g],axis=0)
                            for g in (0,1)],axis=0) for a in (0,1)]
        err=(branches[1]-branches[0])-(labels[1]-labels[0])
        scores[name]=dict(factual=raw,within=centered,branch=err**2)
    return scores


def run(source,dest):
    dest.mkdir(exist_ok=True,parents=True)
    records=[]
    frozen=[]
    for view in ("all","A","B"):
        panels={d:load(source/f"dose{d}.npz",view) for d in (10,1)}
        for day in DAYS:
            train=[r for r in panels[10] if r["day"]!=day]
            mean=float(np.mean([r["x"][:,CUT].mean() for r in train]))
            scale=float(np.std(np.concatenate([r["x"][:,CUT] for r in train])))
            assert scale>0
            def normalized(rows):
                return [dict(r,x=(r["x"]-mean)/scale,target=(r["target"]-mean)/scale) for r in rows]
            tau=.75
            st,y,a,w=combine(normalized(train),tau,"steps")
            dx,dy,da,dw=combine(normalized(train),tau,"direct")
            flows={m:fit(design(st,a,m),y,w) for m in MODELS}
            direct={m:fit(design(dx,da,m),dy,dw) for m in MODELS}
            frozen.append(dict(view=view,day=day,mean=mean,scale=scale,decay=tau,
                               flows={m:v.tolist() for m,v in flows.items()},
                               direct={m:v.tolist() for m,v in direct.items()},
                               training_days=sorted({r["day"] for r in train})))
            for d,panel in panels.items():
                test=[r for r in normalized(panel) if r["day"]==day]
                pairs=[]
                arrays={}
                names=None
                for j,row in enumerate(test):
                    h=states(row["x"],tau)
                    current,earlier=h[:,CUT],h[:,START]
                    swapped=shuffle(current)
                    bag=dict(arm=row["arm"],truth=row["target"]*scale+mean)
                    arrays[f"w{j}_ids"]=row["row"]
                    arrays[f"w{j}_well"]=np.array(row["well"])
                    arrays[f"w{j}_arm"]=np.array(row["arm"])
                    arrays[f"w{j}_truth"]=bag["truth"]
                    arrays[f"w{j}_cut"]=current
                    arrays[f"w{j}_swap_cut"]=swapped
                    for m in MODELS:
                        arrays[f"w{j}_{m}_origin"]=earlier
                        past,_=rollout(earlier,0,m,flows[m],tau,CUT-START)
                        arrays[f"w{j}_{m}_open_cut"]=past
                        pre_err=(past[:,0]-current[:,0])*scale
                        records.append(dict(kind="cut",view=view,dose=d,day=day,well=row["well"],
                                            arm=row["arm"],model=m,hour=0,mse=np.mean(pre_err**2),
                                            raw="",usable=len(h)))
                        for label,point in (("observed",current),("open",past),("skip",earlier)):
                            bag[f"{m}_{label}"]=np.stack([rollout(point,arm,m,flows[m],tau,8)[1]*scale+mean
                                                         for arm in (0,1)])
                        bag[f"{m}_direct"]=np.stack([design(current,arm,m)@direct[m]*scale+mean for arm in (0,1)])
                    bag["memory_swapped"]=np.stack([rollout(swapped,arm,"memory",flows["memory"],tau,8)[1]*scale+mean
                                                    for arm in (0,1)])
                    bag["memory_direct_swapped"]=np.stack([design(swapped,arm,"memory")@direct["memory"]*scale+mean
                                                           for arm in (0,1)])
                    rich="nonlinear_memory"
                    bag[rich+"_swapped"]=np.stack([rollout(swapped,arm,rich,flows[rich],tau,8)[1]*scale+mean
                                                   for arm in (0,1)])
                    names=tuple(k for k in bag if k not in ("arm","truth"))
                    arrays.update({f"w{j}_{k}":bag[k] for k in names})
                    pairs.append(bag)
                    records.append(dict(kind="counts",view=view,dose=d,day=day,well=row["well"],
                                        arm=row["arm"],model="",hour="",mse="",raw=row["raw"],usable=len(h)))
                results=metrics(pairs,names)
                for name,v in results.items():
                    for kind,full in v.items():
                        for t in (1,2,3,4):
                            records.append(dict(kind=kind,view=view,dose=d,day=day,well="",arm="",
                                                model=name,hour=t,mse=full[2*t-1],raw="",usable=""))
                np.savez_compressed(dest/f"RAM_{view}_{d}_{day}.npz",**arrays)
    with (dest/"RESULTS.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (dest/"weights.json").write_text(json.dumps(frozen,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.source,a.out)
