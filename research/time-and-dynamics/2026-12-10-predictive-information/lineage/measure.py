"""Paired risks with nested predictions of the midpoint and fixed-capacity readers."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp")
PREVIOUS = ROOT / "lcw_dynamics_state200_20261210/stage2/lineage"
sys.path.insert(0,str(PREVIOUS))
from run import apply, cv_splits, data, features, project, ridge, weights

DATA = ROOT / "lcw_state_law.6orkOt2q/clonal/groups.npz"
GRID = [(kind,alpha) for kind in ("linear","kernel") for alpha in (.01,.1,1.)]


def mse(p,y):
    return np.mean((p-y)**2,axis=1)


def first(d,tr,te):
    codes=np.unique(d["media"][tr])
    x,m,y = d["obs"][tr].transpose(1,0,2)
    fs,fm = features(d,tr,0,x,codes),features(d,tr,1,m,codes)
    w=weights(d["exp"][tr])
    fit=ridge(np.r_[fs,fm],np.r_[m-x,y-m],np.tile(w/2,2),.15)
    src=d["obs"][te,0]
    return project(src+apply(fit,features(d,te,0,src,codes))),fit


def cross_mid(d,tr,te):
    train_mid=np.empty((len(tr),8))
    for sub,val in cv_splits(d,tr):
        pos=np.searchsorted(tr,val)
        assert np.array_equal(tr[pos],val) and not set(sub)&set(val)
        train_mid[pos]=first(d,sub,val)[0]
    pred,fit=first(d,tr,te)
    return train_mid,pred,fit


def inputs(d,ids,group,predicted,codes,other=None):
    h,m=d["obs"][ids,0],d["obs"][ids,1]
    if other is not None:
        m=d["obs"][other,1]
    history = h if group in ("B","D","F") else np.zeros_like(h)
    middle = predicted if group=="F" else m if group in ("C","D") else np.zeros_like(m)
    return np.c_[d["time"][ids]/4,d["media"][ids,None]==codes,history,middle]


def train_head(x,y,w,setting):
    kind,alpha=setting
    mu=w@x;scale=np.maximum(np.sqrt(w@((x-mu)**2)),.08)
    z=(x-mu)/scale; target=w@y
    if kind=="linear":
        coef=np.linalg.solve((z.T*w)@z+alpha*np.eye(z.shape[1]),(z.T*w)@(y-target))
        kernel_mean=np.empty(0)
    else:
        k=np.exp(-cdist(z,z,"sqeuclidean")/z.shape[1])
        kernel_mean=w@k
        k=k-kernel_mean[None,:]-(k@w)[:,None]+kernel_mean@w
        coef=np.linalg.solve(k+alpha*np.diag(1/w),y-target)
    return dict(mu=mu,scale=scale,target=target,coef=coef,z=z,w=w,kernel_mean=kernel_mean)


def predict(model,x):
    z=(x-model["mu"])/model["scale"]
    if model["kernel_mean"].size:
        k=np.exp(-cdist(z,model["z"],"sqeuclidean")/z.shape[1])
        kw=model["kernel_mean"];w=model["w"]
        z=k-kw[None,:]-(k@w)[:,None]+kw@w
    return project(model["target"]+z@model["coef"])


def prepare(d,tr,te):
    train_mid,test_mid,tfit=cross_mid(d,tr,te)
    codes=np.unique(d["media"][tr])
    pair={k:(inputs(d,tr,k,train_mid,codes),inputs(d,te,k,test_mid,codes)) for k in "ABCDF"}
    return pair,train_mid,test_mid,tfit,codes


def historical_oof(d,tr,settings,forecast):
    """Exclude each outer validation well even from the choice of historical readout."""
    y=d["obs"][:,2];result=np.empty_like(y[tr])
    def evaluate(train,test,setting):
        codes=np.unique(d["media"][train])
        def design(rows):
            return inputs(d,rows,"B",None,codes)
        return forecast(design(train),design(test),y[train],weights(d["exp"][train]),setting,
                        d["obs"][train,0],d["obs"][test,0])
    for sub,val in cv_splits(d,tr):
        inner=cv_splits(d,sub)
        order=np.concatenate([v for _,v in inner])
        costs=[]
        for setting in settings:
            trial=np.concatenate([evaluate(j,v,setting) for j,v in inner])
            costs.append(weights(d["exp"][order])@mse(trial,y[order]))
        result[np.searchsorted(tr,val)]=evaluate(sub,val,settings[np.argmin(costs)])
    return result


def run_fold(d,tr,te,out):
    choice={};grids={};ys=d["obs"][:,2];w=weights(d["exp"][tr])
    inner=cv_splits(d,tr)
    inner_input=[prepare(d,sub,val)[0] for sub,val in inner]
    base_oof=historical_oof(d,tr,GRID,
        lambda x,u,y,w,setting,a,b:predict(train_head(x,y,w,setting),u))
    for k in "ABCDF":
        scores=[]
        for setting in GRID:
            vals=[]; labels=[]
            for (sub,val),pairs in zip(inner,inner_input):
                x,u=pairs[k]; iw=weights(d["exp"][sub])
                vals.append(predict(train_head(x,ys[sub],iw,setting),u))
                labels.append(val)
            idx=np.concatenate(labels);p=np.concatenate(vals)
            scores.append(float(weights(d["exp"][idx])@mse(p,ys[idx])))
        win=int(np.argmin(scores));choice[k]=GRID[win];grids[k]=scores
    pairs,train_mid,pm,tfit,codes=prepare(d,tr,te)
    test_y=ys[te]
    predictions={}; models={}; params={"tr":tr,"te":te,"codes":codes,"base_oof":base_oof,
            "train_mid":train_mid,"pred_mid":pm,"true_mid":d["obs"][te,1],"target":test_y}
    for j,v in enumerate(tfit):
        params["trans_"+str(j)]=v
    for k in "ABCDF":
        x,u=pairs[k]
        models[k]=train_head(x,ys[tr],w,choice[k])
        predictions[k]=predict(models[k],u)
        for key,v in models[k].items():
            params[k+"_head_"+key]=v
    predictions["D_head_predicted"]=predict(models["D"],pairs["F"][1])
    predictions["F_head_measured"]=predict(models["F"],pairs["D"][1])
    predictions["B_persistence"]=d["obs"][te,0]
    predictions["C_persistence"]=d["obs"][te,1]
    # Auxiliary residual heads are deliberately small and identical across information regimes.
    for label,xi,xt in (("measured",d["obs"][tr,1]-train_mid,d["obs"][te,1]-pm),
                         ("predicted",train_mid-d["obs"][tr,0],pm-d["obs"][te,0])):
        residual=ridge(xi,ys[tr]-base_oof,w,.15)
        for c,v in enumerate(residual):
            params[label+"_correction_"+str(c)]=v
        dp=apply(residual,xt)
        predictions["residual_"+label]=project(predictions["B"]+dp)
    owners=[]; donors=[]; near=[]
    for i,v in enumerate(te):
        alts=np.flatnonzero((d["media"][te]==d["media"][v]) &
                            (d["time"][te]==d["time"][v]).all(1)&(te!=v))
        if len(alts):
            distances=np.linalg.norm((d["obs"][te[alts],0]-d["obs"][v,0])/
                                      np.maximum(d["obs"][tr,0].std(0),.08),axis=1)
            near.append(len(owners)+int(np.argmin(distances)))
            owners.extend([i]*len(alts));donors.extend(alts)
    owners=np.asarray(owners,dtype=int);donors=np.asarray(donors,dtype=int);near=np.asarray(near,dtype=int)
    matched=np.unique(owners)
    sw=predict(models["D"],inputs(d,te[owners],"D",pm[owners],codes,te[donors]))
    mseloss=mse(sw,test_y[owners])
    e=np.array([mseloss[owners==j].mean() for j in matched])
    # Express every gain in the same (per-coordinate) mean-square metric.
    gains={};truth=test_y;bp=predictions["B"];r=truth-bp
    for k in ("D","F","residual_measured","residual_predicted"):
        diff=predictions[k]-bp
        cross=float((r*diff).mean());energy=float((diff**2).mean())
        g=float((mse(bp,truth)-mse(predictions[k],truth)).mean())
        assert abs(g-(2*cross-energy))<1.e-12
        gains[k]=dict(alignment=cross,energy=energy,gain=g)
    risks={k:float(mse(v,test_y).mean()) for k,v in predictions.items()}
    risks.update(E=float(e.mean()),D_matched=float(mse(predictions["D"][matched],test_y[matched]).mean()),
                 E_nearest=float(mseloss[near].mean()))
    # Components use own units, subgroup comparisons always paired on identical wells.
    components={}
    for label,sel in (("composition",slice(0,7)),("maturity",slice(7,8))):
        components[label]={k:float(mse(v[:,sel],test_y[:,sel]).mean()) for k,v in predictions.items()}
        loss=mse(sw[:,sel],test_y[owners,sel])
        components[label]["E"]=float(np.mean([loss[owners==j].mean() for j in matched]))
    params.update(predictions,swap=sw,owner=owners,donor=donors,nearest=near,matched=matched)
    previous=None
    if d["exp"][te[0]]=="6":
        with np.load(PREVIOUS/"out/predictions_and_weights.npz") as old:
            assert np.array_equal(old["test"],te)
            previous=float(np.max(abs(old["FSRSopen_mid"]-pm)))
            assert previous<1.e-12
    fold=str(d["exp"][te[0]])
    np.savez_compressed(out/f"experiment_{fold}.npz",**params)
    return dict(wells=len(te),matched=len(matched),swaps=len(sw),grids=grids,selected=choice,risks=risks,
                increments=gains,components=components,frozen_midpoint_max_error=previous)


def audit(path,out):
    d=data(path); records={}; info={}
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest=="a9a3465edc8782acebed5ab07fe2c916f6a24b27e82d10a93b41981a3e677439"
    for exp in ("6","5","4"):
        tr=np.where(d["exp"]!=exp)[0];te=np.where(d["exp"]==exp)[0]
        assert set(d["clone"][tr]).isdisjoint(d["clone"][te])
        records[exp]=run_fold(d,tr,te,out)
        with np.load(path) as f:
            mid=d["rows"][te,1]
            left,right=f["left"][mid],f["right"][mid];ok=np.isfinite(right)
            rho=spearmanr(left[ok],right[ok]).statistic if ok.sum()>2 else np.nan
            info[exp]=dict(wells_with_split=int(ok.sum()),rho=float(rho) if np.isfinite(rho) else None,
                           half_mse=float(np.mean((left[ok]-right[ok])**2)) if ok.any() else None)
    (out/"summary.json").write_text(json.dumps(dict(source=digest,folds=records,midpoint_split_maturity=info),indent=1,allow_nan=False))
    print(json.dumps({k:{arm:round(v["risks"][arm],6) for arm in ("A","B","C","D","E","E_nearest","F")} for k,v in records.items()}))


if __name__=="__main__":
    dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True);audit(DATA,dest)
