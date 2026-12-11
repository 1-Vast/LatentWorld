"""Fixed-encoder Gaussian probability-flow ablation on time-stamped RNA bags."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtri


HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]/"world-model-core/2026-12-02-core-integration/production/inputs/edges.npz"
DIRECTIONS=np.stack([*np.eye(3),*((np.eye(3)[i]+s*np.eye(3)[j])/np.sqrt(2)
                                    for i,j in combinations(range(3),2) for s in (-1,1))])
Q=np.array([.1,.25,.5,.75,.9])


def dataset(path):
    with np.load(path,allow_pickle=False) as f:
        trajectories=f["trajectory_id"]
        steps=f["step_index"]
        pairs=np.array([[np.flatnonzero((trajectories==i)&(steps==j)).item() for j in (0,1)]
                        for i in np.unique(trajectories)])
        a,b=pairs.T
        assert not f["active"].any()
        assert all(f[k].all() for k in ("source_valid","target_valid","source_observed","target_observed"))
        np.testing.assert_array_equal(f["target_id"][a],f["source_id"][b])
        np.testing.assert_array_equal(f["target_x"][a],f["source_x"][b])
        for k in ("split","group_id"):
            np.testing.assert_array_equal(f[k][a],f[k][b])
        split,groups=f["split"][a],f["group_id"][a]
        labels=np.unique(split)
        # HipSci cell-line aliases group multiple trajectories of the same line in this archive.
        assert all(not set(groups[split==u])&set(groups[split==v]) for u,v in combinations(labels,2))
        clock=f["elapsed_hours"][pairs].astype(float)
        np.testing.assert_array_equal(clock,np.broadcast_to([456.,528.],clock.shape))
        x=np.stack([f["source_x"][a],f["target_x"][a],f["target_x"][b]],axis=1).astype(float)
    return x,split,groups,clock/456


def moments(x):
    mean=x.mean(-2)
    c=x-mean[...,None,:]
    return mean,np.swapaxes(c,-2,-1)@c/x.shape[-2]


def advance(state, t, a, b, diffusion):
    m,c=state
    x=np.asarray(t)[...,None]*a
    transition=np.exp(x)
    # expm1(x)/x with the continuous limit at zero.
    def ratio(v):
        return np.divide(np.expm1(v),v,out=np.ones_like(v),where=np.abs(v)>1e-12)
    out_mean=transition*m+np.asarray(t)[...,None]*ratio(x)*b
    variance=2*diffusion*np.asarray(t)[...,None]*ratio(2*x)
    out_cov=c*transition[...,None,:]*transition[...,:,None]+variance[...,:,None]*np.eye(c.shape[-1])
    return out_mean,out_cov


def projection(state):
    m,c=state
    s=np.sqrt(np.maximum(np.einsum("pd,...dk,pk->...p",DIRECTIONS,c,DIRECTIONS),1e-12))
    return m@DIRECTIONS.T,s


def quantiles(state):
    m,s=projection(state)
    return m[...,None]+s[...,None]*ndtri(Q)


def empirical(cell):
    return np.moveaxis(np.quantile(cell@DIRECTIONS.T,Q,axis=-2),0,-1)


def fit(m,c,clock,diffuse,drift_limit=2.):
    src=(m[:,:-1],c[:,:-1])
    target=projection((m[:,1:],c[:,1:]))
    def params(w):
        return w[:3],w[3:6],w[6] if diffuse else 0.
    def residual(w):
        pred=projection(advance(src,clock,*params(w)))
        return np.concatenate([(u-v).ravel() for u,v in zip(pred,target)])
    lower=np.r_[np.full(3,-drift_limit),np.full(3,-4*drift_limit),[0.] if diffuse else []]
    upper=np.r_[np.full(3,1.),np.full(3,4*drift_limit),[2*drift_limit] if diffuse else []]
    start=np.r_[np.zeros(6),[.05] if diffuse else []]
    optimum=least_squares(residual,start,bounds=(lower,upper),max_nfev=120)
    assert optimum.success
    return params(optimum.x)


def features(state,mid=None):
    def pack(q):
        m,c=q
        return np.column_stack((m,np.log(np.maximum(c[:,np.arange(3),np.arange(3)],1e-4)),
                                c[:,[0,0,1],[1,2,2]]))
    return pack(state) if mid is None else np.column_stack((pack(state),pack(mid)))


def ridge(x,y,x_test,penalty):
    center=x.mean(0)
    scale=np.maximum(x.std(0),.05)
    centered=(x-center)/scale
    w=np.linalg.solve(centered.T@centered+penalty*np.eye(x.shape[1]),centered.T@(y-y.mean(0)))
    return ((x_test-center)/scale)@w+y.mean(0)


def fit_direct(x,state,validation_cells,val,x_test):
    # Predict projection moment pairs rather than a full unrestricted covariance.
    mu,std=projection(state)
    y=np.column_stack((mu,np.log(std)))
    p=DIRECTIONS.shape[0]
    def read(h):
        return h[:,:p,None]+np.exp(h[:,p:,None])*ndtri(Q)
    ref=empirical(validation_cells)
    def validation_loss(a):
        return np.mean((read(ridge(x[~val],y[~val],x[val],a))-ref)**2)
    penalty=min((.1,1.,10.,100.),key=validation_loss)
    p_test=read(ridge(x[~val],y[~val],x_test,penalty))
    return p_test,penalty


def fit_direct_change(x,y,val,x_test):
    width=y.shape[1:]
    flat=y.reshape(len(y),-1)
    def loss(p):
        return np.mean((ridge(x[~val],flat[~val],x[val],p)-flat[val])**2)
    penalty=min((.1,1.,10.,100.),key=loss)
    predicted=ridge(x[~val],flat[~val],x_test,penalty)
    return predicted.reshape(len(x_test),*width)


def change_only(pred,end,cut,groups):
    means=[np.mean((pred[groups==g]-(end-cut)[groups==g])**2) for g in np.unique(groups)]
    return dict(change_rmse=float(np.sqrt(np.mean(means))),change_group_mse=means)


def score(pred,cut,end,actual_cut,groups):
    endpoint=(pred-end)**2
    change=(pred-cut-(end-actual_cut))**2
    # Recover projected standard deviations from the symmetric extreme quantiles.
    def sigma(t):
        return (t[..., -1]-t[...,0])/(ndtri(Q[-1])-ndtri(Q[0]))
    sd=(sigma(pred)[...,:3]-sigma(end)[...,:3])**2
    out={}
    for name,mse in (("endpoint",endpoint),("change",change),("axis_quantile_spread",sd)):
        by=[float(mse[groups==g].mean()) for g in np.unique(groups)]
        out.update({name+"_rmse":float(np.sqrt(np.mean(by))),name+"_group_mse":by})
    return out


def main():
    x,split,groups,dt=dataset(SOURCE)
    tr=split=="train"
    ts=split=="test"
    va=split=="val"
    tv=~ts
    training=x[tr].reshape(-1,x.shape[-1])
    center=training.mean(0)
    _,s,v=np.linalg.svd(training-center,full_matrices=False)
    basis=v[:3].T/(s[:3]/np.sqrt(len(training)))
    x=(x-center)@basis
    m,c=moments(x)
    source=(m[ts,0],c[ts,0])
    actual_final=empirical(x[ts,2])
    end_template=empirical(x[tr,2]).mean(0)
    cut_template=empirical(x[tr,1]).mean(0)
    open_input=features((m[:,0],c[:,0]))
    final_direct,fd=fit_direct(open_input[tv],(m[tv,2],c[tv,2]),x[va,2],va[tv],open_input[ts])
    cut_direct,cd=fit_direct(open_input[tv],(m[tv,1],c[tv,1]),x[va,1],va[tv],open_input[ts])
    results={}
    params={"direct_open_penalties":[cd,fd]}
    for diffuse in (False,True):
        name="diffusive" if diffuse else "deterministic"
        params[name]=fit(m[tr],c[tr],dt[tr],diffuse)
    params["diffusive_relaxed_bound"]=fit(m[tr],c[tr],dt[tr],True,4.)
    params["diffusive_fixed_drift_no_diffusion"]=(*params["diffusive"][:2],0.)
    for h in (0,1):
        eval_cut=empirical(x[ts,1,h::2])
        live_cash=moments(x[ts,1,1-h::2])
        fitting_cut=moments(x[:,1,1-h::2])
        observed_features=features((m[:,0],c[:,0]),fitting_cut)
        observed_direct,obs_penalty=fit_direct(observed_features[tv],(m[tv,2],c[tv,2]),x[va,2],
                                               va[tv],observed_features[ts])
        params[f"direct_observed_penalty_half_{h}"]=obs_penalty
        forecast={"template":(end_template,cut_template),"persistence":(empirical(x[ts,0]),)*2,
                  "direct_open":(final_direct,cut_direct),
                  "direct_observed":(observed_direct,quantiles(live_cash))}
        change_target=empirical(x[:,2])-empirical(x[:,1,h::2])
        for mode,design in (("open",open_input),("observed",observed_features)):
            change_pred=fit_direct_change(design[tv],change_target[tv],va[tv],design[ts])
            results.setdefault("direct_change_"+mode,[]).append(
                change_only(change_pred,actual_final,eval_cut,groups[ts]))
        results.setdefault("common_change",[]).append(
            change_only(np.broadcast_to(change_target[tr].mean(0),actual_final.shape),
                        actual_final,eval_cut,groups[ts]))
        for name, model in params.items():
            if not isinstance(model,tuple):
                continue
            middle=advance(source,dt[ts,0],*model)
            saved=tuple(np.array(a,copy=True) for a in middle)
            end=advance(saved,dt[ts,1],*model)
            for exact,sequential in zip(advance(source,dt[ts].sum(1),*model),end):
                np.testing.assert_allclose(exact,sequential,atol=1e-11)
            shifted=(source[0]+np.roll(saved[0]-source[0],1,axis=0),saved[1])
            for variant,seed in (("open",saved),("observed",live_cash),("swap_drift",shifted)):
                forecast[name+"_"+variant]=(quantiles(advance(seed,dt[ts,1],*model)),quantiles(seed))
        for method,(pred,pred_cut) in forecast.items():
            results.setdefault(method,[]).append(score(pred,pred_cut,actual_final,eval_cut,groups[ts]))
    stats={name:{k:float(np.sqrt(np.mean([h[k]**2 for h in v]))) for k in v[0] if k.endswith("_rmse")}
           for name,v in results.items()}
    record=dict(source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                counts={k:int(sum(split==k)) for k in np.unique(split)},test_groups=int(len(np.unique(groups[ts]))),
                parameters={k:[v[0].tolist(),v[1].tolist(),float(v[2])] if isinstance(v,tuple) else v
                            for k,v in params.items()},aggregate=stats,half_fold_scores=results)
    (HERE/"jerber_scores.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
