"""External real-time queries with a hidden start and a training calendar cutoff."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


DIGEST = "45fee8343a78d97d1d2b21c128d993bf5fcd7e01cb2db01e0b24657e26903e56"
CONDITIONS = ("Dox", "2i", "serum")
# Temperature, asymptotic duration of tail slope (days), memory half-life,
# direct penalty, direct input skip. Both routes have a ten-entry budget.
GRID = (
    (.25, .5, .5, .01, 0.), (.5,.5,1.,.1,0.), (1.,.5,2.,1.,0.),
    (.25,1.,2.,.01,.5), (.5,1.,4.,.1,.5), (1.,1.,8.,1.,.5),
    (.25,2.,8.,.01,1.), (.5,2.,32.,.1,1.), (1.,2.,64.,1.,1.),
    (.5,0.,1e9,10.,1.)
)


def rmse(pred,truth):
    return np.sqrt(np.square(pred-truth).mean(axis=-1))


def data(panel,condition,batch):
    idx=np.flatnonzero((panel["condition"]==condition)&(panel["batch"]==batch))
    order=idx[np.argsort(panel["days"][idx])]
    days=panel["days"][order]
    assert len(days)==len(np.unique(days))
    return days,panel["x"][order]


class Reference:
    def __init__(self,days,x):
        self.days,self.x=days,x
        self.mean=x.mean(0)
        self.sd=np.maximum(x.std(0),.08)
        norm=(x-self.mean)/self.sd
        _,_,v=np.linalg.svd(norm,full_matrices=False)
        self.basis=v[:min(6,len(x)-1)].T
        z=norm@self.basis
        self.distance_floor=max(float(np.median(np.mean(np.diff(z,axis=0)**2,axis=1))),1e-6)
        t=days[-4:]-days[-4:].mean()
        self.slope=t@(x[-4:]-x[-4:].mean(0))/(t@t)
        self.grid=np.arange(days[0],days[-1]+2.01,.25)

    def curve(self,h,tail):
        phase=np.atleast_1d(h)
        ix=np.searchsorted(self.days,phase,side="right").clip(1,len(self.days)-1)
        p=((phase-self.days[ix-1])/(self.days[ix]-self.days[ix-1])).clip(0,1)[:,None]
        result=self.x[ix-1]*(1-p)+self.x[ix]*p
        if tail>0:
            after=np.maximum(phase-self.days[-1],0)
            result+=(-tail*np.expm1(-after/tail))[:,None]*self.slope
        return result

    def clock(self,source,temp,tail,mode="posterior",actual=None):
        if mode=="oracle":
            return np.array([actual]),np.ones(1)
        if mode=="nearest":
            potential=self.days
        else:
            potential=self.grid
        projected=((self.curve(potential,tail)-source)/self.sd)@self.basis
        dist=np.mean(projected**2,axis=-1)
        if mode=="nearest":
            k=int(np.argmin(dist))
            return potential[k:k+1],np.ones(1)
        if mode=="uniform":
            return potential,np.ones(len(potential))/len(potential)
        prob=np.exp(-(dist-dist.min())/(2*temp*self.distance_floor))
        return potential,prob/prob.sum()

    def world(self,source,steps,cfg,control="posterior",actual=None):
        temp,tail,half,_,_=cfg
        if control=="flat_tail":
            tail=0.
        clock=control if control in ("uniform","nearest","oracle") else "posterior"
        phase,p=self.clock(source,temp,tail,clock,actual)
        origin=float(p@phase)
        residual=source-self.curve(phase,tail)
        if control=="no_residual":
            residual=np.zeros_like(residual)
        for dt in steps:
            if control=="uniform_intervals":
                dt=.5
            if control!="frozen_clock":
                phase=phase+dt
            residual=residual*np.exp2(-dt/half)
        return p@(self.curve(phase,tail)+residual),origin

    def features(self,source,h,cfg):
        phase,p=self.clock(source,cfg[0],cfg[1])
        mean=p@phase
        span=self.days[-1]-self.days[0]
        tau=(mean-self.days[0])/span
        uncertainty=np.sqrt(p@((phase-mean)**2))/span
        z=((source-self.mean)/self.sd)@self.basis
        return np.r_[z,z*h,tau,uncertainty,h,h*tau]

    def direct(self,cfg):
        design=[]; target=[]
        for i in range(len(self.days)-1):
            for j in range(i+1,min(len(self.days),i+4)):
                h=self.days[j]-self.days[i]
                design.append(self.features(self.x[i],h,cfg))
                target.append(self.x[j]-cfg[4]*self.x[i])
        a,y=np.array(design),np.array(target)
        center,base=a.mean(0),y.mean(0)
        sd=np.maximum(a.std(0),.1)
        z=(a-center)/sd
        gram=z@z.T
        strength=cfg[3]*max(1e-8,np.trace(gram)/len(gram))
        weights=z.T@np.linalg.solve(gram+strength*np.eye(len(z)),y-base)
        return lambda src,dt:base+((self.features(src,dt,cfg)-center)/sd)@weights+cfg[4]*src


def pairs(n,cut,full):
    return [(i,j) for i in range(n-1) for j in range(i+1,min(i+4,n))
            if full or j>cut]


def evaluate(train_t,train_x,query_t,query_x,ij,world_cfg,direct_cfg,diagnostics):
    ref=Reference(train_t,train_x)
    direct=ref.direct(direct_cfg)
    controls=("uniform","nearest","no_residual","frozen_clock","flat_tail","uniform_intervals","oracle")
    predictions={k:[] for k in (("world","direct","persistence","last_anchor")+controls if diagnostics else ("world","direct"))}
    meta=[]
    for i,j in ij:
        src=query_x[i]
        steps=np.diff(query_t[i:j+1])
        z,start=ref.world(src,steps,world_cfg)
        predictions["world"].append(z)
        predictions["direct"].append(direct(src,steps.sum()))
        if diagnostics:
            predictions["persistence"].append(src)
            predictions["last_anchor"].append(train_x[-1])
            for k in controls:
                val,_=ref.world(src,steps,world_cfg,k,query_t[i])
                predictions[k].append(val)
        meta.append((i,j,query_t[i],query_t[j],start,any(steps==.25),query_t[i]>train_t[-1]))
    actual=np.stack([query_x[j] for _,j in ij])
    return {k:np.stack(v) for k,v in predictions.items()},np.array(meta),actual


def develop(t,x,nfit):
    temp=[]
    for share in (.50,.72):
        m=int(np.ceil(share*nfit))
        ij=pairs(nfit,m-1,False)
        vals=[]
        for cfg in GRID:
            pred,_,actual=evaluate(t[:m],x[:m],t[:nfit],x[:nfit],ij,cfg,cfg,False)
            vals.append({k:float(rmse(v,actual).mean()) for k,v in pred.items()})
        temp.append(dict(fit_days=t[:m].tolist(),development_latest=float(t[nfit-1]),comparisons=vals))
    choose={k:int(np.argmin([sum(c["comparisons"][i][k] for c in temp) for i in range(len(GRID))])) for k in ("world","direct")}
    return dict(nfit=nfit,grids=GRID,development=temp,selected=choose)


def main(args):
    assert sha256(args.panel.read_bytes()).hexdigest()==DIGEST
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.panel,allow_pickle=False) as archive:
        frozen={}
        for cond in CONDITIONS:
            t,x=data(archive,cond,"C1")
            frozen[cond]=develop(t,x,int(.65*len(t)))
        (args.out/"frozen.json").write_text(json.dumps(frozen,indent=2,allow_nan=False))
        scores={}; vectors={}
        for cond in CONDITIONS:
            t,x=data(archive,cond,"C1")
            qt,q=data(archive,cond,"C2")
            np.testing.assert_array_equal(t,qt)
            f=frozen[cond]; first=f["nfit"]
            c,d=[GRID[f["selected"][k]] for k in ("world","direct")]
            for mode in ("future","full_reference"):
                m=first if mode=="future" else len(t)
                ij=pairs(len(t),m-1,mode=="full_reference")
                preds,meta,y=evaluate(t[:m],x[:m],qt,q,ij,c,d,True)
                tag=cond+"_"+mode
                vectors[tag+"_meta"]=meta
                vectors[tag+"_truth"]=y
                for method,val in preds.items():
                    vectors[tag+"_"+method]=val
                masks={"all":np.ones(len(ij),bool), "two_or_three_step":meta[:,1]-meta[:,0]>=2,
                       "six_hour_step":meta[:,5].astype(bool),"source_after_cut":meta[:,6].astype(bool),
                       "source_at_or_before_cut":meta[:,6]==0}
                scores[tag]={"fit_end":float(t[m-1]),"start_day_mae":float(np.mean(np.abs(meta[:,2]-meta[:,4]))),
                             "slices":{key:{"n":int(mask.sum()),"mean_rmse":{k:float(rmse(v[mask],y[mask]).mean()) for k,v in preds.items()}}
                                       for key,mask in masks.items() if mask.any()}}
    np.savez_compressed(args.out/"predictions.npz",**vectors)
    (args.out/"scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False))
    print(json.dumps({k:{m:round(s["slices"]["all"]["mean_rmse"][m],6) for m in ("world","direct","persistence","nearest")}
                      for k,s in scores.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
