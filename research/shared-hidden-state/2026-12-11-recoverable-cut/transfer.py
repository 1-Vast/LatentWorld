"""Freeze a static-atlas state and source dynamics before reading cardiac RNA."""

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar

from atlas_forecast import load, stage_residual, rank8
from natural_kernel import balance
from residual import PANEL_HASH, rms, ridge


GEOM_HASH = "632685c610a17f3e45ace13eab24252cf478ac489756748e879cbeac967f72b8"
EDGE_HASH = "047cf2912515bc49f8e76ea194be01e33e16970ac4f50b82b4384fb231531443"


def dynamics(meta, raw_x, raw_y, basis, scale, train, p):
    _,pool,donor,_,_,_,_,_,interval=meta.values()
    reduced = dict(meta, split=np.where(train,"train","outside"))
    (x,y),_ = stage_residual(reduced,raw_x,raw_y)
    z1 = (x[:,:p]/scale)@basis
    z2 = (y[:,:p]/scale)@basis
    weight = balance(pool[train],donor[train])
    dt = interval[train]/96
    fitted = []
    for u,v in zip(z1[train].T,z2[train].T):
        found = minimize_scalar(lambda k:weight@((u*np.exp(-dt*k)-v)**2),
                                bounds=(0.,4.),method="bounded")
        assert found.success
        fitted.append(found.x)
    return np.asarray(fitted),z1,z2,x,y


def choose(meta, x, y, basis, scale, train, p):
    study,pool,donor,_,_,_,_,time,interval=meta.values()
    folds = []
    reference = set(zip(np.tile(study,2),np.r_[time,time+interval]))
    for g in sorted(set(pool[train])):
        val = train & (pool==g)
        subset = train & ~np.isin(donor,donor[val])
        present = set(zip(np.tile(study[subset],2),np.r_[time[subset],(time+interval)[subset]]))
        if present != reference:
            continue
        rate,left,right,_,_ = dynamics(meta,x,y,basis,scale,subset,p)
        pred = left[val]*np.exp(-interval[val,None]/96.*rate)
        change = pred-right[val]
        frozen = left[val]-right[val]
        for h in np.unique(time[val]):
            q = time[val]==h
            change[q] -= change[q].mean(0)
            frozen[q] -= frozen[q].mean(0)
        folds.append((str(g),str(study[np.flatnonzero(val)[0]]),np.mean(change**2-frozen**2,axis=0)))
    gains = {s: np.stack([row[2] for row in folds if row[1]==s]).mean(0) for s in np.unique(study)}
    effect = np.stack(list(gains.values())).mean(0)
    return sorted(np.argsort(-effect,kind="stable")[:2].tolist()),gains,folds


def clock(x,t):
    coeff = -np.expm1(-np.asarray(t)/96)
    return np.column_stack((x,x*coeff[...,None]))


def external(data,batch,p,basis,scale,rate,selected,direct,full,readout):
    results,forecasts = {},{}
    for start in (0,1):
        for half in (0,1):
            x = data[:,start,:,half,:p]/scale
            y = np.asarray(data[:,start,:,1-half,p:],dtype=np.float64)
            z = x@basis
            for pool in sorted(set(batch)):
                val = batch==pool
                tag = f"start{start+1}_half{half}_batch{pool}"
                truth = np.stack((y[val,2],y[val,2]-y[val,1],y[val,2]))
                methods = {}
                choices = [(f"hold_{a}_{b}",(a,b)) for a,b in combinations(range(len(rate)),2)]
                choices += [("all_move",()),("all_persist",range(len(rate))),("selected_hold",selected)]
                for name,ids in choices:
                    k = rate.copy()
                    k[list(ids)] = 0.
                    step = np.exp(-k)
                    cut = z[val,0]*step
                    final = cut*step
                    methods[name] = np.stack((final@readout,(final-cut)@readout,(z[val,1]*step)@readout))
                for name,features,head in (("equal_axes_direct",z,direct),("full_direct",x,full)):
                    later = clock(features[val,0],192.)@head
                    earlier = clock(features[val,0],96.)@head
                    methods[name] = np.stack((later,later-earlier,clock(features[val,1],96.)@head))
                methods["common"] = np.zeros_like(truth)
                results[tag] = {}
                for name,value in methods.items():
                    error = value-truth
                    error -= error.mean(1,keepdims=True)
                    results[tag][name] = np.sqrt(np.mean(error**2,axis=(1,2)))
                forecasts[tag] = dict(truth=truth,predictions=methods)
    return results,forecasts


def main(edge,geometry,cardiac,out):
    for path,digest in ((edge,EDGE_HASH),(geometry,GEOM_HASH),(cardiac,PANEL_HASH)):
        assert sha256(path.read_bytes()).hexdigest()==digest
    meta,x0,x1,aa,bb,cov = load(edge,geometry)
    study,pool,donor,role,si,ti,_,t,h = meta.values()
    train = role=="train"
    p = len(aa)
    (x,_),_ = stage_residual(meta,x0,x1)
    scale = np.maximum(np.std(x[train,:p],axis=0),.05)
    basis = rank8(cov/np.outer(scale,scale))
    rate,z0,z1,x,y = dynamics(meta,x0,x1,basis,scale,train,p)
    selected,gains,folds = choose(meta,x0,x1,basis,scale,train,p)
    readout = ridge(np.vstack((z0[train],z1[train])),np.vstack((x[train,p:],y[train,p:])),.04)
    direct = ridge(clock(z0[train],h[train]),y[train,p:],.1)
    full = ridge(clock(x[train,:p]/scale,h[train]),y[train,p:],.1)
    with np.load(geometry) as g:
        identifiers = g["genes"][np.r_[aa,bb]]
    with np.load(cardiac) as f:
        np.testing.assert_array_equal(np.char.partition(identifiers,".")[...,0],np.r_[f["input_genes"],f["output_genes"]])
        scores,forecasts = external(f["samples"],f["batch"],p,basis,scale,rate,selected,direct,full,readout)
    summary = dict(source_donors=int(len(np.unique(donor[train]))),source_folds=[row[0] for row in folds],
                   retained=selected,rate_per_96h=rate,source_gain_for_persistence=gains,external=scores)
    encode = lambda a:a.tolist()
    out.mkdir(parents=True,exist_ok=True)
    (out/"scores.json").write_text(json.dumps(summary,default=encode,indent=2,allow_nan=False)+chr(10),encoding="utf-8")
    (out/"forecast.json").write_text(json.dumps(forecasts,default=encode,allow_nan=False)+chr(10),encoding="utf-8")
    np.savez_compressed(out/"weights.npz",basis=basis,scale=scale,rates=rate,retained=selected,
                        direct=direct,full=full,head=readout)


if __name__ == "__main__":
    main(*(Path(s) for s in sys.argv[1:]))
