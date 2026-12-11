"""Nested held-prefix branch scoring for the IRIS measured-state and protocol-only tasks."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from operators import action_features, cp_approx, exp_median, interaction, ridge_coef, tucker_approx


ROUTES=("open","measured","direct")
# (type, compression rank, output step, ridge penalty)
SPECS=[("shrink",0,.65,0),("cp",1,.25,.4),("cp",2,.35,.4),("dense",0,.25,.4),
       ("tucker",2,.35,.4),("common",0,.5,.4),("reliable",2,.35,.4),("support",2,.5,.4),
       ("mainpairs",0,.25,.4),("cp",3,.4,2.),("oneaxis",1,.5,.4),("joint",2,.25,.4),
       ("paircp",2,.25,.4),("both",2,.4,.4),("interaction_shrink",0,.5,0)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(args):
    with gzip.open(args.annotation,"rt") as f:
        rows=sorted(csv.DictReader(f),key=lambda r:int(r["barcode_number"]))
    assert [int(r["barcode_number"]) for r in rows]==list(range(1,97))
    keys=[k[6:] for k in rows[0] if k.startswith("step2_") and "code" not in k and "step3" not in k]
    first=np.array([[int(row["step2_"+k]) for k in keys] for row in rows])
    last=np.array([[int(row["step3_"+k]) for k in keys] for row in rows],dtype=float)
    prefixes,g=np.unique(first,axis=0,return_inverse=True)
    raw=np.load(args.counts)
    counts=raw["counts"]
    y=np.log1p(10000*counts/np.maximum(counts.sum(1,keepdims=True),1))
    mid={g[i]:i for i in range(len(g)) if raw["n"][i]>=10 and min(last[i])<0}
    ends={i:np.flatnonzero((g==i)&(raw["n"]>=10)&(last.min(1)>=0)) for i in mid}
    linked=sorted(i for i in ends if len(ends[i]))
    branches=[i for i in linked if len(ends[i])>=2]
    assert len(branches)==6 and len(linked)==12
    return dict(g=g,first=prefixes.astype(float),last=last,y=y,mid=mid,ends=ends,linked=linked,branches=branches)


class Fold:
    def __init__(self,d,train,shuffle=False):
        self.d,self.train=d,np.array(train)
        idx=np.concatenate([d["ends"][i] for i in train])
        w=np.concatenate([np.full(len(d["ends"][i]),1/len(d["ends"][i])) for i in train])
        w/=w.sum()
        self.genes=np.argsort(-(w@d["y"][idx]),kind="stable")[:64]
        self.y=d["y"][:,self.genes]
        self.action=d["last"]
        self.index=idx
        self.weights=w
        self.ij={g:np.array(list(itertools.combinations(d["ends"][g],2)),dtype=int).reshape(-1,2)
                 for g in d["linked"]}
        groups=[g for g in train if len(self.ij[g])]
        pairs=np.concatenate([self.ij[g] for g in groups])
        self.i,self.j=pairs.T
        self.pw=np.concatenate([np.full(len(self.ij[g]),1/len(self.ij[g])) for g in groups])
        self.dy=self.y[self.i]-self.y[self.j]
        x=d["first"]
        # No endpoint RNA enters state estimates. PCA uses training middle samples only.
        allmid=np.zeros((len(x),64))
        for g in d["linked"]:
            allmid[g]=self.y[d["mid"][g]]
        center=allmid[train].mean(0)
        basis=np.linalg.svd(allmid[train]-center,full_matrices=False)[2][:4].T
        zm=(allmid-center)@basis
        zm/=np.maximum(zm[train].std(0),.03)
        def estimate(t):
            xm=x[t].mean(0)
            return (x-xm)@ridge_coef(x[t]-xm,zm[t]-zm[t].mean(0),np.ones(len(t)),1.)+zm[t].mean(0)
        zp=estimate(self.train)
        for g in train:
            zp[g]=estimate(self.train[self.train!=g])[g]
        xd=x-x[train].mean(0)
        if shuffle:
            order=np.random.default_rng(732).permutation(self.train)
            zm[self.train]=zm[order]
            zp[self.train]=zp[order]
            xd[self.train]=xd[order]
        self.z={"measured":zm,"open":zp,"direct":xd}
        # How well is each coordinate cross-predicted from the prefix? Training-only estimate.
        self.reliable=np.clip(1-np.mean((zp[train]-zm[train])**2,0)/
                              np.maximum(zm[train].var(0),1e-8),0,1)
        a=self.action[idx]; yc=w @ self.y[idx]; ac=w @ a
        c=ridge_coef(a-ac,self.y[idx]-yc,w,.1)
        self.base=(self.action-ac)@c+yc
        loc=exp_median(self.y[idx])
        med={tuple(k):exp_median(self.y[idx[(a==k).all(1)]]) for k in np.unique(a,axis=0)}
        self.geo=np.array([med.get(tuple(k),loc) for k in self.action])

    def error(self,p,g):
        i,j=self.ij[g].T
        return float(np.sqrt(((p[i]-p[j]-(self.y[i]-self.y[j]))**2).mean(1)).mean())

    def measured_in_state(self,route):
        return route=="measured"


class Model:
    def __init__(self,f,route):
        self.f,self.route=f,route
        self.main=f.base.copy()
        self.components=[]

    def component(self,block,z):
        coef,kind,scale,sub,support=block
        x=z[:,sub]*scale
        a=action_features(self.f.action,kind=="paircp")
        phi=interaction(x[self.f.d["g"]],a)
        delta=phi@coef
        if support is not None:
            nuisance,basis=support
            u=phi-a@nuisance
            norm=(u*u).sum(1)
            mass=((u@basis.T)**2).sum(1)
            gate=np.divide(mass,norm,out=np.ones_like(norm),where=norm>1e-12)
            delta*=np.clip(gate,0,1)[:,None]
        return delta

    def predict(self,z=None,proposal=None):
        z=self.f.z[self.route] if z is None else z
        total=self.main.copy()
        for coef,block in self.components:
            total+=coef*self.component(block,z)
        if proposal is not None:
            kind,amt,value=proposal
            if kind=="shrink":total*=amt
            elif kind=="interaction_shrink":total=self.main+amt*(total-self.main)
            elif kind=="main":total+=amt*value
            else:total+=amt*self.component(value,z)
        return total

    def propose(self,spec):
        kind,rank,amt,penalty=spec
        if kind in ("shrink","interaction_shrink"): return kind,amt,None
        f=self.f; i,j=f.i,f.j
        p=self.predict(); resid=f.dy-(p[i]-p[j])
        a=action_features(f.action,kind in ("paircp","mainpairs"))
        ad=a[i]-a[j]
        if kind in ("common","mainpairs"):
            return "main",amt,a@ridge_coef(ad,resid,f.pw,penalty)
        z=f.z[self.route]
        sub=slice(0,1) if kind=="oneaxis" else slice(None)
        scale=(np.sqrt(f.reliable) if self.route!="direct" and kind in ("reliable","both")
               else np.ones(z.shape[1]))[sub]
        def features(states):
            return interaction((states[:,sub]*scale)[f.d["g"][i]],ad)
        phi=features(z)
        w=f.pw
        if kind=="joint" and self.route!="direct":
            other=f.z["open" if self.route=="measured" else "measured"]
            otherpred=self.predict(other)
            phi=np.vstack((phi,features(other))); w=np.tile(w,2)
            resid=np.vstack((resid,f.dy-(otherpred[i]-otherpred[j])))
        out=ridge_coef(phi,resid,w,penalty).reshape(z[:,sub].shape[1],ad.shape[1],-1)
        if kind=="tucker":
            out=tucker_approx(out,rank)
        elif kind!="dense":
            out=cp_approx(out,rank)
        support=None
        if kind in ("support","both"):
            nuisance=np.linalg.pinv(ad,rcond=1e-10)@phi
            residual=phi-ad@nuisance
            _,s,vt=np.linalg.svd(residual,full_matrices=False)
            keep=s>1e-9*max(1,np.linalg.norm(phi))
            support=nuisance,vt[keep]
        return "block",amt,(out.reshape(phi.shape[1],-1),kind,scale,sub,support)

    def accept(self,proposal):
        kind,amt,value=proposal
        if kind in ("shrink","interaction_shrink"):
            if kind=="shrink":self.main*=amt
            self.components=[(a*amt,b) for a,b in self.components]
        elif kind=="main":self.main+=amt*value
        else:self.components.append((amt,value))


def tune(d,held,route):
    dev=[g for g in d["branches"] if g not in held]
    models=[Model(Fold(d,[g for g in d["linked"] if g not in (*held,h)]),route) for h in dev]
    trace=[]
    for rnd,spec in enumerate(SPECS,1):
        candidates=[m.propose(spec) for m in models]
        current=[m.predict() for m in models]
        new=[m.predict(proposal=c) for m,c in zip(models,candidates)]
        oldloss=[m.f.error(p,h) for m,p,h in zip(models,current,dev)]
        newloss=[m.f.error(p,h) for m,p,h in zip(models,new,dev)]
        maximum=max(float(np.max(abs((p-q)[m.f.d["ends"][h]]))) for m,p,q,h in zip(models,current,new,dev))
        active=max(abs(np.array(oldloss)-newloss))
        ok=bool(np.mean(newloss)<np.mean(oldloss)-1e-10)
        trace.append(dict(round=rnd,old=oldloss,new=newloss,delta_endpoint=maximum,
                          delta_group_metric=float(active),accept=ok))
        if ok:
            for m,c in zip(models,candidates):m.accept(c)
    return trace


def fitted(f,route,trace):
    model=Model(f,route)
    for spec,row in zip(SPECS,trace):
        if row["accept"]:model.accept(model.propose(spec))
    return model


def code_lock(args):
    return {p.name:sha(p) for p in (args.counts,args.annotation,Path(__file__),
                    Path(__file__).with_name("operators.py"),Path(__file__).with_name("PROTOCOL.md"))}


def write(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")


def develop(args,d):
    results={}
    for g,h in itertools.combinations(d["branches"],2):
        results[f"{g}_{h}"]={route:tune(d,(g,h),route) for route in ROUTES}
    write(args.out/"development.json",dict(lock=code_lock(args),folds=results))


def evaluate(args,d):
    lock=json.loads((args.out/"development.json").read_text())
    assert lock["lock"]==code_lock(args)
    rows=[]; arrays={}
    for (g,h) in itertools.combinations(d["branches"],2):
        name=f"{g}_{h}"; trace=lock["folds"][name]
        train=[k for k in d["linked"] if k not in (g,h)]
        f=Fold(d,train); perm=Fold(d,train,shuffle=True)
        pred=dict(zero=np.zeros_like(f.y),common=f.base,geomed=f.geo)
        for route in ROUTES:
            model=fitted(f,route,trace[route]); state=f.z[route]
            wrong=state.copy();wrong[[g,h]]=wrong[[h,g]]
            const=np.broadcast_to(state[train[0]],state.shape)
            pred[route]=model.predict()
            pred[route+"_swap"]=model.predict(wrong)
            pred[route+"_zero_state"]=model.predict(np.zeros_like(state))
            pred[route+"_constant"]=model.predict(const)
            pred[route+"_shuffle_train"]=fitted(perm,route,trace[route]).predict()
            # Unfactorized interaction with the same RNA/protocol information, one fixed ridge fit.
            simple=Model(f,route);simple.accept(simple.propose(("dense",0,1.,.4)))
            pred[route+"_linear"]=simple.predict()
        for k in (g,h):
            pair=f.ij[k]; i,j=pair.T; tag=f"f{name}_g{k}"
            a=set(map(tuple,f.action[f.index]))
            seen=np.array([tuple(f.action[u]) in a and tuple(f.action[v]) in a for u,v in pair])
            diff=f.y[i]-f.y[j]
            arrays[tag+"_truth"]=diff; arrays[tag+"_seen"]=seen; arrays[tag+"_genes"]=f.genes
            scores={}
            for method,p in pred.items():
                val=p[i]-p[j];arrays[tag+"_"+method]=val
                e=np.sqrt(((val-diff)**2).mean(1))
                scores[method]=dict(rmse=float(e.mean()),seen=float(e[seen].mean()) if seen.any() else None,
                                    unseen=float(e[~seen].mean()) if (~seen).any() else None)
            rows.append(dict(key=tag,prefix=int(k),partner=int(h if k==g else g),pairs=len(i),seen=int(seen.sum()),scores=scores))
    unit={}
    for key in rows[0]["scores"]:
        unit[key]={str(g):float(np.mean([r["scores"][key]["rmse"] for r in rows if r["prefix"]==g])) for g in d["branches"]}
    write(args.out/"scores.json",dict(lock=sha(args.out/"development.json"),rows=rows,prefix=unit,
                                     mean={k:float(np.mean(list(v.values()))) for k,v in unit.items()}))
    np.savez_compressed(args.out/"predictions.npz",**arrays)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("develop","evaluate"))
    for name in ("counts","annotation","out"):p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    d=read(args)
    (develop if args.phase=="develop" else evaluate)(args,d)
