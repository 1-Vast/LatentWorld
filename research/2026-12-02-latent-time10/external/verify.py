"""Independently rebuild WOT clocks, fit direct primal ridges, and compare raw endpoints."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(z,c,b):
    keys=sorted((t,v) for t,v,cc,bb in zip(z["days"],z["x"],z["condition"],z["batch"]) if c==cc and b==bb)
    return np.array([a for a,_ in keys]),np.stack([b for _,b in keys])


class Replay:
    def __init__(self,t,x,cfg):
        self.t,self.x,self.cfg=t,x,cfg
        self.mean=x.mean(0)
        self.sd=np.maximum(.08,x.std(0))
        xx=(x-self.mean)/self.sd
        _,_,s=np.linalg.svd(xx,full_matrices=False)
        self.load=s[:min(6,len(x)-1)].T
        self.width=max(1e-6,np.median(np.mean(np.diff(xx@self.load,axis=0)**2,axis=1)))
        tail_t=t[-4:]-np.mean(t[-4:])
        self.grad=np.linalg.lstsq(tail_t[:,None],x[-4:]-x[-4:].mean(0),rcond=None)[0][0]
        self.grid=t[0]+.25*np.arange(int(round((t[-1]+2-t[0])/.25))+1)

    def curve(self,times,decay):
        t=np.atleast_1d(times)
        base=np.column_stack([np.interp(t,self.t,y) for y in self.x.T])
        if decay:
            base+=np.outer(decay*(1.-np.exp(-np.maximum(t-self.t[-1],0)/decay)),self.grad)
        return base

    def origins(self,v,mode,decay,day=None):
        if mode=="oracle": return np.array([day]),np.ones(1)
        grid=self.t if mode=="nearest" else self.grid
        if mode=="uniform":return grid,np.full(len(grid),1/len(grid))
        dist=np.sum((((v-self.curve(grid,decay))/self.sd)@self.load)**2,axis=1)/self.load.shape[1]
        if mode=="nearest":
            return np.array([grid[np.argmin(dist)]]),np.ones(1)
        logmass=-.5*dist/(self.cfg[0]*self.width)
        mass=np.exp(logmass-np.max(logmass))
        return grid,mass/sum(mass)

    def world(self,v,dt,nstep,key,day):
        _,d,half,_,_=self.cfg
        if key=="flat_tail":d=0.
        if key=="uniform_intervals":dt=.5*nstep
        t,w=self.origins(v,key,d,day)
        first=self.curve(t,d)
        future=self.curve(t+(0 if key=="frozen_clock" else dt),d)
        if key!="no_residual":future=future+(v-first)*2**(-dt/half)
        return np.average(future,axis=0,weights=w),np.average(t,weights=w)

    def feature(self,v,h):
        t,w=self.origins(v,"world",self.cfg[1])
        avg=np.average(t,weights=w)
        tau=(avg-self.t[0])/np.ptp(self.t)
        dev=np.sqrt(np.average((t-avg)**2,weights=w))/np.ptp(self.t)
        row=((v-self.mean)/self.sd)@self.load
        return np.concatenate([row,row*h,[tau,dev,h,tau*h]])

    def fit_direct(self):
        training=[(i,j) for j in range(len(self.t)) for i in range(max(0,j-3),j)]
        a=np.stack([self.feature(self.x[i],self.t[j]-self.t[i]) for i,j in training])
        b=np.stack([self.x[j]-self.cfg[4]*self.x[i] for i,j in training])
        mu,sd=a.mean(0),a.std(0).clip(.1)
        standardized=(a-mu)/sd
        gram=standardized.T@standardized
        alpha=self.cfg[3]*max(1e-8,np.trace(gram)/len(a))
        w=np.linalg.solve(gram+alpha*np.eye(len(gram)),standardized.T@(b-b.mean(0)))
        return lambda v,h:b.mean(0)+((self.feature(v,h)-mu)/sd)@w+self.cfg[4]*v


def verify(args):
    scores=json.loads((args.run/"scores.json").read_text())
    frozen=json.loads((args.run/"frozen.json").read_text())
    error={};counts={}
    def check(key,a,b):
        maximum=float(np.max(np.abs(np.array(a)-b)))
        np.testing.assert_allclose(a,b,atol=2e-9,rtol=1e-10)
        error[key]=max(error.get(key,0.),maximum)
        counts[key]=counts.get(key,0)+1
    with np.load(args.panel) as z,np.load(args.run/"predictions.npz") as store:
        for c in ("Dox","2i","serum"):
            t,x=read(z,c,"C1")
            qt,q=read(z,c,"C2")
            np.testing.assert_array_equal(t,qt)
            lock=frozen[c]; n=lock["nfit"]
            assert n==int(.65*len(t))
            for frac,report in zip((.50,.72),lock["development"]):
                train=int(np.ceil(frac*n))
                np.testing.assert_array_equal(t[:train],report["fit_days"])
                assert t[n-1]==report["development_latest"]
                dev=[(i,j) for i in range(n) for j in range(i+1,min(n,i+4)) if j>=train]
                for cfg,mean in zip(lock["grids"],report["comparisons"]):
                    r=Replay(t[:train],x[:train],cfg)
                    direct=r.fit_direct()
                    own=[]; baseline=[]
                    for i,j in dev:
                        h=t[j]-t[i]
                        a,_=r.world(x[i],h,j-i,"world",None)
                        own.append(np.linalg.norm(a-x[j])/np.sqrt(x.shape[1]))
                        baseline.append(np.linalg.norm(direct(x[i],h)-x[j])/np.sqrt(x.shape[1]))
                    check("development",[np.mean(own),np.mean(baseline)],[mean["world"],mean["direct"]])
            for key in ("world","direct"):
                mean=np.mean([[v[key] for v in c["comparisons"]] for c in lock["development"]],axis=0)
                assert np.argmin(mean)==lock["selected"][key]
            for mode in ("future","full_reference"):
                tag=c+"_"+mode
                m=n if mode=="future" else len(t)
                own=Replay(t[:m],x[:m],lock["grids"][lock["selected"]["world"]])
                direct=Replay(t[:m],x[:m],lock["grids"][lock["selected"]["direct"]]).fit_direct()
                meta=store[tag+"_meta"]; truth=store[tag+"_truth"]
                ix=[(i,j) for i in range(len(t)) for j in range(i+1,min(len(t),i+4)) if mode=="full_reference" or j>=m]
                np.testing.assert_array_equal(meta[:,:2],ix)
                np.testing.assert_array_equal(truth,np.stack([q[j] for i,j in ix]))
                keys=list(scores[tag]["slices"]["all"]["mean_rmse"])
                for k in keys:
                    prediction=[]
                    for l,(i,j) in enumerate(ix):
                        dt=qt[j]-qt[i]
                        if k=="direct": value=direct(q[i],dt)
                        elif k=="persistence": value=q[i]
                        elif k=="last_anchor": value=x[m-1]
                        else:
                            value,stage=own.world(q[i],dt,j-i,k,qt[i])
                            if k=="world":check("phase",stage,meta[l,4])
                        prediction.append(value)
                    check("predictions",prediction,store[tag+"_"+k])
                    losses=np.linalg.norm(np.stack(prediction)-truth,axis=1)/np.sqrt(truth.shape[1])
                    masks={"all":np.ones(len(ix),bool),"two_or_three_step":np.array([j-i>=2 for i,j in ix]),
                           "six_hour_step":np.array([.25 in np.diff(t[i:j+1]) for i,j in ix]),
                           "source_after_cut":np.array([i>=m for i,j in ix]),"source_at_or_before_cut":np.array([i<m for i,j in ix])}
                    for key,mask in masks.items():
                        if mask.any():
                            row=scores[tag]["slices"][key]
                            assert row["n"]==int(mask.sum())
                            check("summaries",losses[mask].mean(),row["mean_rmse"][k])
    return dict(counts=counts,max_abs_difference=error)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",required=True,type=Path)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    result=verify(args)
    args.out.write_text(json.dumps(result,indent=2))
    print(result)
