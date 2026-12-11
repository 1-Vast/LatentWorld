"""Withhold a complete 4h history/action cell and a participant in the same fold."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

SIGNS=np.array([1.,-1.,-1.,1.])


def table(panel):
    with np.load(panel,allow_pickle=False) as f:
        unit=f["unit"].astype(str); h=f["history"].astype(int); a=f["action"].astype(int); stage=f["stage"].astype(int)
        y=f["expression"];ids=f["gene"].astype(str)
    if not np.array_equal(np.unique(stage),[0,1,2]):raise ValueError("Expected 0/1/4h registration stages")
    names=np.unique(unit)
    rows=np.array([[[np.flatnonzero((unit==u)&(2*h+a==k)&(stage==t)).item() for k in range(4)] for t in range(3)] for u in names])
    assert len(names)==7 and len(np.unique(rows))==84
    return y,names,rows,ids


def fit_query(y,rows,held,omitted):
    train=np.arange(len(rows))!=held
    early=rows[train,:2,:]; seen=np.array([k for k in range(4) if k!=omitted])
    late=rows[train,2][:,seen]
    ex=np.asarray(y[early],dtype=float); ey=np.asarray(y[late],dtype=float)
    allowed=np.isfinite(ex).all((0,1,2)) & np.isfinite(ey).all((0,1))
    score=np.flatnonzero(allowed & (ex[:,0].mean((0,1))>np.log(2)))
    ex=ex[...,score]; ey=ey[...,score]
    group=ex.mean(0); x=group[1,seen]; end=ey.mean(0)
    x0=x.mean(0);y0=end.mean(0)
    # Subtract the third seen point to obtain two independent, measured recovery secants.
    X=x[:2]-x[2];Y=end[:2]-end[2]
    gram=X@X.T
    assert np.linalg.eigvalsh(gram)[0]>1e-10
    dual=np.linalg.solve(gram,X)
    # Same pre-bout physical observations for both prospective leg roles within each history.
    b=np.asarray(y[np.ix_(rows[held,0],score)],float)
    personal=np.where(np.isfinite(b),b,group[0]).reshape(2,2,-1).mean(1)
    common=group[0].reshape(2,2,-1).mean(1)
    cuts=group[1]+np.repeat(personal-common,2,axis=0)
    # Marker set and update trained only on early data. No scored gene is read at the held 1h cut.
    deviations=ex[:,1]-group[1]
    marker=np.argsort(-deviations.var(axis=(0,1)),kind="stable")[:15]
    keep=np.setdiff1d(np.arange(len(score)),marker)
    residuals=ex[:,1]-group[1]-np.repeat(ex[:,0].reshape(-1,2,2,len(score)).mean(2)-common,2,axis=1)
    flat=residuals.reshape(-1,len(score))
    U=flat[:,marker]
    M=U.T@U
    gain=np.linalg.solve(M+np.eye(len(marker))*(np.trace(M)/len(marker)+1e-8),U.T@flat)
    observed=np.asarray(y[np.ix_(rows[held,1],score[marker])],float)
    innovation=np.where(np.isfinite(observed),observed-cuts[:,marker],0.)
    updated=cuts+innovation@gain
    out=dict(score=score,keep=keep,marker=marker,training_early=early,training_late=late,seen=seen,
             X=X,Y=Y,dual=dual,base_x=x0,base_y=y0,cuts=cuts,updated=updated,gain=gain,held=held,omitted=omitted)
    # Unobserved endpoint benchmarks. At no point is the target donor or the missing 4h cell fitted.
    additive=np.empty_like(cuts);additive[seen]=end
    additive[omitted]=-(SIGNS[seen]@end)/SIGNS[omitted]
    for budget,c in (("open",cuts),("obs15",updated)):
        center=c-x0
        coord=center@dual.T
        unsupported=center-coord@X
        for rho in (0.,.5,1.):
            key=budget+"_secant_"+str(rho)
            out[key]=y0+coord@Y+rho*unsupported
        out[budget+"_prior_carry"]=c+(y0-x0)
        # Additive 4h means share the same budget via the fitted early conditional deviations.
        out[budget+"_add"]=additive+(c-group[1])
    return out


def main(panel,out,platform_out=False):
    y,names,rows,ids=table(panel)
    with np.load(panel,allow_pickle=False) as raw:
        platforms=raw["platform"].astype(str)[rows[:,0,0]]
        assert np.all(raw["platform"].astype(str)[rows]==platforms[:,None,None])
    out.mkdir(parents=True,exist_ok=True);records=[];verification=[]
    for i,u in enumerate(names):
        fit_units=np.flatnonzero((platforms!=platforms[i]) | (np.arange(len(names))==i)) if platform_out else np.arange(len(names))
        fit_held=np.flatnonzero(fit_units==i).item()
        for k in range(4):
            f=fit_query(y,rows[fit_units],fit_held,k)
            selected=f["score"]; keep=f["keep"]
            truth=y[np.ix_(rows[i,2],selected)]; t1=y[np.ix_(rows[i,1],selected)]
            keep=keep[np.isfinite(truth[:,keep]).all(0) & np.isfinite(t1[:,keep]).all(0)]
            if not len(keep):raise ValueError("No comparable held reads")
            a=f["seen"]
            for budget in ("open","obs15"):
                c=f["cuts"] if budget=="open" else f["updated"]
                for method in ("secant_0.0","secant_0.5","secant_1.0","prior_carry","add"):
                    v=f[budget+"_"+method]
                    e=v-truth
                    for metric,err in (("omitted_endpoint",e[k]),("late_change",(v[k]-c[k])-(truth[k]-t1[k])),
                           ("double_difference",SIGNS@e),("within_history_branch",e[2*(k//2)+1]-e[2*(k//2)])):
                        records.append((u,k,budget,method,metric,float(np.mean(err[keep]**2))))
            np.testing.assert_allclose(f["dual"]@f["X"].T,np.eye(2),atol=1e-8)
            assert not np.isin(f["training_late"],rows[:,2,k]).any()
            # The data cannot constrain the action of recovery on this component of the early interaction.
            q=SIGNS@f["cuts"]; perp=q-(q@f["dual"].T)@f["X"]
            verification.append(dict(held=str(u),arm=k,interaction_outside_fraction=float(perp@perp/max(q@q,1e-15))))
            if i==0 and k==3:
                poisoned=y.copy();poisoned[rows[:,2,k]]+=199.;poisoned[rows[i,2]]-=92.
                again=fit_query(poisoned,rows[fit_units],fit_held,k)
                for key in f:np.testing.assert_array_equal(f[key],again[key])
            np.savez_compressed(out/f"held{i}_arm{k}.npz",**f,fit_units=names[fit_units],valid_scored=keep,truth=truth,truth_1h=t1)
    frame=pd.DataFrame(records,columns=["unit","cell","budget","method","metric","mse"])
    frame.to_csv(out/"losses.csv",index=False)
    per=frame.groupby(["budget","method","metric","unit"]).mse.mean()
    summary={}
    for (b,m,k),s in per.groupby(["budget","method","metric"]):
        summary.setdefault(b,{}).setdefault(m,{})[k]=dict(rmse=float(s.mean()**.5),by_unit={u:float(v**.5) for (*_,u),v in s.items()})
    (out/"summary.json").write_text(json.dumps(dict(risks=summary,folds=verification,
        held_all_target_cell_labels_poisoned=True,platform_out=platform_out,
        training_donors_by_test={str(u):[str(v) for j,v in enumerate(names) if i!=j and (not platform_out or platforms[i]!=platforms[j])] for i,u in enumerate(names)},
        scope="28 correlated folds; 7 donors and 4 complete unseen 4h branches. Early 1h means of all arms known in training, matched 15-marker or open forecast at test."),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("panel","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--platform-out",action="store_true",help="Use only donors on the opposite sequencing platform for training.")
    main(**vars(p.parse_args()))

