"""Freeze a one-minute optical operator and test a rank-one, recoverable write."""

import argparse
import csv
from pathlib import Path

import numpy as np

from optical import compare_windows


EARLY=8
MEM=np.array([2,3])
ALPHA=np.exp(-1/np.array([4.,12.]))
INPUT_ALPHA=np.exp(-1/np.array([2.,8.]))


def affine_fit(x,y,w,pen=.003):
    w=w/w.sum()
    reg=pen*np.ones(x.shape[1])
    reg[0]=0
    return np.linalg.solve(x.T@(w[:,None]*x)+np.diag(reg),x.T@(w[:,None]*y))


def raw(path):
    with np.load(path,allow_pickle=False) as d:
        return d["y"].astype(float),d["light"].astype(int)


def filters(y,u,center,scale):
    standard=(y-center)/scale
    shape=(*standard.shape,6)
    states=np.full(shape,np.nan)
    low=np.zeros((len(y),2))
    traces=np.zeros(2)
    previous=np.zeros(len(y))
    for t in range(y.shape[1]):
        current=standard[:,t]
        good=np.isfinite(current)
        low[good]=low[good]*ALPHA+current[good,None]*(1-ALPHA)
        low[~good]=0
        traces=traces*INPUT_ALPHA+u[t]
        states[good,t]=np.column_stack([current[good],previous[good],low[good],
                                        np.broadcast_to(traces,(good.sum(),2))])
        previous=np.where(good,current,np.nan)
    return states


def design(z,a):
    return np.column_stack([np.ones(len(z)),z,a,a*z,(z[:,4:5]*z[:,0:1])])


def step(z,a,coef):
    u=np.broadcast_to(a,(len(z),1))
    y=design(z,u)@coef
    return np.column_stack([y,z[:,0],ALPHA*z[:,2:4]+(1-ALPHA)*y,INPUT_ALPHA*z[:,4:6]+u])


def roll(z,actions,coef):
    v=z.copy()
    output=[]
    for a in actions:
        v=step(v,a,coef)
        output.append(v[:,0])
    return v,np.stack(output,axis=1)


def fit_operator(panels,sources):
    xs,ys,as_,weights=[],[],[],[]
    for date in sources:
        states,u=panels[date]
        pairs=compare_windows(u)
        for b,d,_ in pairs:
            for t in (b,d):
                here=states[:,t-1:t+8].reshape(-1,6)
                next_=states[:,t:t+9,0].ravel()
                action=np.tile(u[t:t+9],len(states))[:,None]
                good=np.isfinite(here).all(1)&np.isfinite(next_)
                if good.sum()<12:
                    continue
                xs.append(here[good]);ys.append(next_[good,None]);as_.append(action[good])
                weights.append(np.full(good.sum(),1/(len(pairs)*2*good.sum())))
    x,a,w=np.concatenate(xs),np.concatenate(as_),np.concatenate(weights)
    return affine_fit(design(x,a),np.concatenate(ys),w)


def innovations(panels,sources,coef):
    x,y,w,unit=[],[],[],[]
    for date in sources:
        z,u=panels[date]
        pairs=compare_windows(u)
        for b,d,_ in pairs:
            for t in (b,d):
                earlier=z[:,t-EARLY-1]
                measured=z[:,t-1]
                valid=np.isfinite(earlier).all(1)&np.isfinite(measured).all(1)
                early=earlier[valid]
                if len(early)<12:
                    continue
                past,_=roll(early,u[t-EARLY:t],coef)
                x.append(early);y.append(measured[valid][:,MEM]-past[:,MEM])
                w.append(np.full(len(early),1/(len(early)*len(pairs)*2)))
                unit.extend([date]*len(early))
    return np.concatenate(x),np.concatenate(y),np.concatenate(w),np.array(unit)


def order_pairs(u,lag):
    lists={}
    last=-1
    for t,a in enumerate(u):
        if last>=0 and t>=30 and t+lag+9<len(u):
            age=t-last
            if 5<=age<=55 and int(a)+int(u[t+lag])==1 and u[t:t+lag+9].sum()==1:
                lists.setdefault(age,[[],[]])[int(a)].append(t)
        if a:
            last=t
    matched=[]
    for age,(late,early) in sorted(lists.items()):
        candidates=sorted((abs(a-b),a,b) for a in early for b in late if abs(a-b)>=30)
        used=set()
        for _,a,b in candidates:
            if a not in used and b not in used:
                matched.append((a,b,age));used.update((a,b))
    return matched


def contrast_metric(coef,z):
    # Local derivative of the actual fitted response, not a claimed biological mechanism.
    design_r=np.eye(6)[MEM]
    seenA=np.r_[1,np.zeros(8,dtype=int)]
    seenB=np.zeros(9,dtype=int)
    derivatives=[]
    for axis in design_r:
        eps=.0001
        def get(x):
            return (roll(x,seenA,coef)[1]-roll(x,seenB,coef)[1])[:,[2,5,8]]
        derivatives.append((get(z+eps*axis)-get(z-eps*axis))/(2*eps))
    v=np.stack(derivatives,axis=-1).reshape(-1,2)
    return v.T@v/len(v)


def projection(cov,metric):
    # Best rank-one projection of predicted residuals in fixed task quadratic norm.
    eig,vec=np.linalg.eigh(cov+.001*np.eye(2))
    half=(vec*np.sqrt(eig))@vec.T
    inverse=(vec/np.sqrt(eig))@vec.T
    _,axes=np.linalg.eigh(half@metric@half)
    w=axes[:,-1:]
    return inverse@w@w.T@half


def write(cut,r):
    output=cut.copy()
    output[:,MEM]+=r
    return output


def evaluate(folder,out):
    out.mkdir(exist_ok=True,parents=True)
    files={p.stem:raw(p) for p in sorted(folder.glob("min3_mean*.npz"))}
    assert len(files)==6
    rows=[]
    for date in files:
        train=[d for d in files if d!=date]
        base=np.concatenate([files[d][0][:,:400].ravel() for d in train])
        mid,scale=np.nanmean(base),np.nanstd(base)
        panels={d:(filters(y,u,mid,scale),u) for d,(y,u) in files.items()}
        coef=fit_operator(panels,train)
        x,y,w,units=innovations(panels,train,coef)
        a=np.column_stack([np.ones(len(x)),x])
        e=affine_fit(a,y,w)
        legal=np.empty_like(y)
        for g in train:
            use=units!=g
            legal[~use]=a[~use]@affine_fit(a[use],y[use],w[use])
        centered=legal-(w/w.sum())@legal
        cov=centered.T@((w/w.sum())[:,None]*centered)
        metric=contrast_metric(coef,x[::41])
        maps={"static_rank1":projection(cov,np.eye(2)),
              "action_rank1":projection(cov,metric)}
        z,u=panels[date]
        for lag in (6,12):
            pairs=order_pairs(u,lag)
            losses=[]
            saved=dict(coef=coef,innovation=e,action_metric=metric,source_covariance=cov,
                       scale=scale,center=mid,**maps)
            for t1,t2,age in pairs:
                length=lag+9
                za=[z[:,t-EARLY-1] for t in (t1,t2)]
                zr=[z[:,t-1] for t in (t1,t2)]
                y=[z[:,t:t+length,0] for t in (t1,t2)]
                keep=np.logical_and.reduce([np.isfinite(r).all(1) for r in za+zr+y])
                if keep.sum()<12:
                    continue
                actual=np.stack([r[keep] for r in y])
                pre=[r[keep] for r in za]
                observed=[r[keep] for r in zr]
                cuts=[roll(v,u[t-EARLY:t],coef)[0] for v,t in zip(pre,(t1,t2))]
                predicted=[np.column_stack([np.ones(len(v)),v])@e for v in pre]
                skipped=[np.column_stack([v[:,:4],c[:,4:]]) for v,c in zip(pre,cuts)]
                candidates={"skip":skipped,"frozen":cuts,"observed_cut":observed,
                            "observed_memory":[write(c,m[:,MEM]-c[:,MEM]) for c,m in zip(cuts,observed)],
                            "full_recovery":[write(c,r) for c,r in zip(cuts,predicted)],
                            "swapped_recovery":[write(c,np.roll(r,1,axis=0)) for c,r in zip(cuts,predicted)]}
                candidates.update({name:[write(c,r@mat) for c,r in zip(cuts,predicted)]
                                   for name,mat in maps.items()})
                programs=[u[t:t+length] for t in (t1,t2)]
                index=len(losses)
                saved[f"pair{index}_true"]=actual
                saved[f"pair{index}_programs"]=programs
                saved[f"pair{index}_clock"]=[t1,t2,age]
                measure={}
                for name,cs in candidates.items():
                    # Each physical prefix population gets both action strings from the same cut.
                    forecasts=np.stack([[roll(c,p,coef)[1] for p in programs] for c in cs])
                    # axis 0 = prefix population; axis 1 = plan; factual arm on diagonal
                    branch=np.mean(forecasts[:,0]-forecasts[:,1],axis=(0,1))
                    contrast=(branch-(actual[0]-actual[1]).mean(0))*scale
                    pair_level=np.stack([forecasts[0,0]-actual[0],forecasts[1,1]-actual[1]])*scale
                    measure[name]=(np.mean(contrast[lag+2:]**2),
                                   np.mean(pair_level[:,:,lag+2:]**2),
                                   np.mean((np.stack(cs)[:,:,MEM]-np.stack(observed)[:,:,MEM])**2)*scale**2)
                    saved[f"pair{index}_{name}_cuts"]=cs
                    saved[f"pair{index}_{name}_forecast"]=forecasts
                losses.append(measure)
            if not losses:
                continue
            for name in losses[0]:
                metrics=np.mean([r[name] for r in losses],axis=0)
                rows.append(dict(held=date,lag=lag,model=name,pairs=len(losses),
                                 branch_mse=metrics[0],factual_mse=metrics[1],memory_mse=metrics[2]))
            np.savez_compressed(out/f"{date}_{lag}.npz",**saved)
    with (out/"OPTICAL_ORDER.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    evaluate(a.source,a.out)
