import itertools
import json
import sys
from pathlib import Path

import numpy as np

from estimator import Ridge, corr
from geometry import observable_basis

ROOT=Path("/root/autodl-tmp/lcw_functional_branch30_20261203")
sys.path.append(str(ROOT))
from panel import encode, expr, load, ridge


def scored(y,p):
    i,j=np.triu_indices(len(y),1)
    picks=np.isclose(p,p.max(),atol=1e-9,rtol=0)
    return [np.sqrt(np.mean(((y[i]-y[j])-(p[i]-p[j]))**2)),y.max()-y[picks].mean(),
            np.isclose(y[picks],y.max(),atol=1e-10,rtol=0).mean()]


def run(geometry_fn=None,prefix="lung",measured_only=False):
    c=json.loads(Path("frozen.json").read_text())["world"]
    if measured_only:
        c={**c,"teacher":1.}
    lines,genes,actions,x,par,mid,groups,meta=load(ROOT)
    expr_path=ROOT/"raw/dtp_rna.gz"
    if not expr_path.exists():expr_path=ROOT/"raw/dtpRNA.get.gz"
    samples,express=expr(expr_path)
    rr={k:np.array([express[g] for g in genes]).T[[j for j,n in enumerate(samples) if n.startswith(k)]]
        for line in lines for k in [line+"_DMSO_",line+"_osi_DTP_"]}
    tab=np.array([[np.median([y[np.where(ids==a)[0][0]] for row,_,_,ids,y in groups if row==i and a in ids])
                   for a in range(len(actions))] for i in range(len(lines))])
    assert np.isfinite(tab).all()
    records=[]
    archives={}
    weights={}
    for fold,held in enumerate(itertools.combinations(range(len(lines)),2)):
        held=np.array(held)
        train=np.array([i for i in range(len(lines)) if i not in held])
        real=train[np.isfinite(mid[train]).all(1)]
        assert len(real)>=2
        z,_,xp,e=encode(x,par,mid,train)
        origin=(xp-e["center"])@e["basis"]
        m=(mid[:,e["ix"]]-par[:,e["ix"]])@e["basis"]-e["delta"]
        pred=z-origin-e["delta"]
        scale=np.maximum(m[real].std(axis=0),.03)**c["scale"]
        u=m/scale
        v=pred/scale
        n=u.shape[1]
        if len(real)>2:
            halves=[]
            oof=[]
            for i in real:
                idx=real[real!=i]
                reg=Ridge(origin[idx],m[idx],np.ones(len(idx)),12.)
                oof.append(reg(origin[[i]])[0]/scale)
                a=rr[lines[i]+"_osi_DTP_"][:,e["ix"]]
                b=rr[lines[i]+"_DMSO_"][:,e["ix"]]
                assert len(a)==len(b)==3
                # Replicate arrays on both ends are disjoint across the two estimates.
                halves.append(np.stack([a[0]-b[0],a[1:].mean(0)-b[1:].mean(0)])@e["basis"]/scale)
            halves=np.array(halves)
            rho=np.clip(corr(np.array(oof),u[real]),0,1)
            rep=np.clip(corr(halves[:,0],halves[:,1]),0,1)
        else:rho=rep=np.zeros(n)
        base=tab[train].mean(axis=0)
        goal=tab-base
        observed=Ridge(u[real],goal[real],np.ones(len(real)),12.)
        slopes=observed.coef.T/observed.scale
        slopes=slopes-slopes.mean(axis=0)
        slopes/=np.maximum(.015,np.linalg.norm(slopes,axis=1,keepdims=True))
        if geometry_fn is None:
            B=observable_basis(c,u[real],np.ones(len(real)),rho,rep,slopes)
        else:
            B=geometry_fn(real,train,origin,m,scale,rr,lines,e,tab,measured_only)
        def project(d):
            return ((1-c['nonlinear'])*d+c['nonlinear']*c['clip']*np.tanh(d/c['clip']))@B*c["strength"]
        def features(z,src):
            return np.column_stack([z,c['origin_cross']*(z[:,:,None]*src[:,None,:]).reshape(len(z),-1),c['modulate']*z**2])
        U,V=project(u),project(v)
        X=np.vstack([features(V[train],origin[train]),features(U[real],origin[real])])
        Y=np.vstack([goal[train],goal[real]])
        w=np.r_[np.full(len(train),1-c["teacher"]),np.full(len(real),c["teacher"]*len(train)/len(real))]
        model=Ridge(X,Y,w,c["readout"])
        def read(delta,src):
            change=model(features(delta,src))-model(features(np.zeros_like(delta),src))
            return base+c['shrink']*(change-change.mean(1,keepdims=True))
        xc=xp[train].mean(0)
        alpha=ridge(xp[train]-xc,goal[train])
        preds=dict(common=np.tile(base,(2,1)),open=read(V[held],origin[held]),wrong=read(V[held[::-1]],origin[held]),
                   measured=read(U[held],origin[held]),direct=base+(xp[held]-xc)@alpha)
        for k,v in preds.items():archives[f"{fold}_{k}"]=v
        for key,v in dict(train=train,held=held,base=base,axis=B,rho=rho,rep=rep,std=scale,head=model.coef,
                          head_center=model.center,head_scale=model.scale,head_mean=model.mean,ridge=alpha,
                          **{"encoder_"+k:v for k,v in e.items()}).items():weights[f"{fold}_{key}"]=v
        for pos,i in enumerate(held):
            for menu,(li,_,_,ids,y) in enumerate(groups):
                if i!=li or len(y)<2:continue
                name=f"{fold}_{i}_{menu}"
                archives[name+"_labels"]=y
                archives[name+"_ids"]=ids
                records.append(dict(fold=fold,line=lines[i],position=pos,menu=menu,n=len(y),
                    metrics={k:scored(y,v[pos,ids]) for k,v in preds.items() if np.isfinite(v[pos]).all()}))
    def aggregate(rows):
        summary={}
        for name in ("common","open","wrong","measured","direct"):
            scores=[]
            for label in lines:
                a=[r["metrics"][name] for r in rows if r["line"]==label and name in r["metrics"]]
                if a:scores.append(np.mean(a,axis=0))
            if scores:
                summary[name]=dict(zip(("contrast_rmse","regret","hit"),np.mean(scores,axis=0).tolist()))
                summary[name]["lines"]=len(scores)
        return summary
    result=dict(primary=aggregate(records),matched=aggregate([r for r in records if "measured" in r["metrics"]]),
                lines=lines,menus=len({r["menu"] for r in records}),folds=15,actions=len(actions))
    np.savez_compressed(prefix+"-predictions.npz",**archives)
    np.savez_compressed(prefix+"-weights.npz",**weights)
    Path(prefix+"-records.json").write_text(json.dumps(records))
    Path(prefix+"-summary.json").write_text(json.dumps(result,indent=2))
    print(result)
    return result


if __name__=="__main__":run()
