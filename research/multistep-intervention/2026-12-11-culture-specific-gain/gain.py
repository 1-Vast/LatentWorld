"""Test cultivation-specific growth information with held plates and real arms."""
from dataclasses import replace
import argparse
import json
from pathlib import Path

import numpy as np

from branch_fit import menus
from correction import match_arms
from serial_flow import evolve, flow_features, fit_ridge, load
from transport import extra_panel


TAUS = (24.,72.,168.,336.,np.inf)
RIDGES = (.001,.01,.1,1.)
HOURS = (48.,96.)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def slope(t,y):
    x=(t-t.mean())/24
    return float(x@y/(x@x))


def covariates(c, decision):
    t,y=c.time,c.count
    k=t.searchsorted(decision)-1
    cut=t[k]
    start=(t<0)&(t>=-30)
    predose=np.flatnonzero(start)
    e,l=predose[::2],predose[1::2]
    assert len(e)>=3 and len(l)>=3
    # The observation ends before both the placebo window and the final anchor.
    m=np.flatnonzero((t>=cut-32)&(t<=cut-8))
    if len(m)<3 or k-m[-1]<2:
        raise ValueError(f"Missing separate recent and placebo observations for {c.plate} {c.well} at {decision}")
    first_placebo=m[-1]+1
    return k,dict(initial=slope(t[start],y[start]),initial_even=slope(t[e],y[e]),
                  initial_odd=slope(t[l],y[l]), recent=slope(t[m],y[m]),
                  placebo=float((y[k]-y[first_placebo])*24/(t[k]-t[first_placebo])),
                  last_recent_h=float(t[m[-1]]))


def collect(groups, fitted, config, lines, corrected):
    output=[]
    for plate,decision,prefix,extra,arms,source,horizons in groups:
        table=[]
        for a,c in arms:
            k,x=covariates(c,decision)
            known=replace(c,pulse=prefix)
            z=evolve(known,c.time[[k]],config)[0]
            table.append((a,c,k,x,z))
        means={key:np.mean([x[key] for a,c,k,x,z in table])
               for key in ("initial","initial_even","initial_odd","recent")}
        for h in horizons:
            rows=[]
            for a,c,k,x,z in table:
                idx=np.argmin(abs(c.time-decision-h))
                target=c.time[idx]
                if abs(target-decision-h)>5 or target<c.time[k] or source=="train" and target>360:
                    continue
                if not a and len(c.pulse)>len(prefix) and c.pulse[len(prefix)][0]<=target:
                    continue
                reference=[]
                for candidate in (0,1):
                    plan=replace(c,pulse=prefix+((extra,) if candidate else ()))
                    base=evolve(plan,[target],config,start=c.time[k],state=z)-z
                    reference.append(float(flow_features(c,np.array([target-c.time[k]]),base,"linear",lines)[0]@fitted))
                if (c.plate,c.well) in corrected:
                    raw_clock, corr=corrected[c.plate,c.well]
                    at=np.searchsorted(raw_clock,[c.time[k],target])
                    assert np.max(abs(raw_clock[at]-c.time[[k,idx]]))<1e-6
                    corr_y=float(corr[at[1]]-corr[at[0]])
                else:
                    corr_y=None
                y=float(c.count[idx]-c.count[k])
                rows.append(dict(plate=plate,decision=decision,horizon=h,role=a,well=c.well,
                                 row=c.well[0],cut=c.time[k],target=target,action_start=extra[0],
                                 action_stop=extra[1],dose=c.dose,base=reference[a],reference=reference,actual=y,
                                 corrected=corr_y,placebo=x["placebo"],last_recent_h=x["last_recent_h"],
                                 **{key:float(x[key]-means[key]) for key in means}))
            if min(sum(r["role"]==a for r in rows) for a in (0,1))<6:
                continue
            assert len({(r["cut"],r["target"]) for r in rows})==1
            output.extend(rows)
    return output


def grouped(rows, fields):
    result={}
    for j,r in enumerate(rows):
        result.setdefault(tuple(r[f] for f in fields),[]).append(j)
    return [np.array(v) for v in result.values()]


def center(x,groups):
    out=x.copy()
    for g in groups:
        out[g]-=x[g].mean(axis=0)
    return out


def weights(rows,groups):
    gplate=grouped(rows,("plate",))
    w=np.zeros(len(rows))
    for block in gplate:
        eligible=[g for g in groups if g[0] in block]
        for g in eligible:
            w[g]=1/(len(g)*len(eligible)*len(gplate))
    np.testing.assert_allclose(w.sum(),1)
    return w


def predict_states(rows,budget,tau):
    keys=np.array([f"{r['plate']}/{r['decision']}/{r['well']}" for r in rows])
    _, first, index=np.unique(keys,return_index=True,return_inverse=True)
    state=np.array([rows[j]["initial"]*np.exp(-rows[j]["cut"]/tau) for j in first])
    if budget=="observed":
        recent=np.array([rows[j]["recent"] for j in first])
        state=(state+recent)/2
    return state[index]


def feature(rows, budget, tau, family, v=None):
    def get(k):
        return np.array([r[k] for r in rows])

    c,t,role,dose=(get(k) for k in ("cut","target","role","dose"))
    low,high = get("action_start"), np.minimum(t,get("action_stop"))
    ini, recent = get("initial"),get("recent")
    interval=np.maximum(0,high-low)
    if v is None:
        v=predict_states(rows,budget,tau)
    if np.isinf(tau):
        advance=t-c
        amount=interval
    else:
        advance=-tau*np.expm1(-(t-c)/tau)
        amount=-tau*np.exp(-(low-c)/tau)*np.expm1(-interval/tau)
    prog=v*advance/24
    action=v*role*dose*amount/24
    if family=="flow":
        return np.c_[prog,action]
    if family=="prognostic":
        return prog[:,None]
    if family=="direct_flexible":
        # Same pre-action readings and known physical future.
        p=ini*(t-c)/24
        a=ini*role*dose*interval/24
        terms=[p,a,a*ini,p*ini]
        if budget=="observed":
            q=recent*(t-c)/24
            b=recent*role*dose*interval/24
            terms.extend([q,b,b*recent,q*recent])
        return np.column_stack(terms)
    raise ValueError(family)


def fit(rows,budget,tau_options,family):
    groups=grouped(rows,("plate","decision","horizon","role"))
    plate=np.array([r["plate"] for r in rows])
    residual=center(np.array([r["actual"]-r["base"] for r in rows]),groups)
    w=weights(rows,groups)
    preferences=[]
    for tau in tau_options:
        x=center(feature(rows,budget,tau,family),groups)
        for lam in RIDGES:
            err=[]
            for p in sorted(set(plate)):
                te=plate==p
                b=fit_ridge(x[~te],residual[~te],w[~te]/w[~te].sum(),lam)
                err.append(float(np.average((x[te]@b-residual[te])**2,weights=w[te])))
            preferences.append((float(np.mean(err)),tau,lam,x))
    risk,tau,lam,x=min(preferences,key=lambda q:q[0])
    coef=fit_ridge(x,residual,w,lam)
    return dict(cv=risk,tau=None if np.isinf(tau) else tau,alpha=lam,coefficients=coef.tolist())


def score(rows,pred,branches,train,budget):
    def get(data,k):
        return np.array([r[k] for r in data])
    xkey="initial" if budget=="open" else "recent"
    cut_value=float(np.median(get(train,xkey)))
    by={}
    for plate in ("GH1915","GH2003","GH1950"):
        selected=np.flatnonzero(get(rows,"plate")==plate)
        subset=[rows[j] for j in selected]
        blocks=grouped(subset,("decision","horizon","role"))
        w=weights(subset,blocks)
        vals=dict(raw=get(subset,"actual"),author=get(subset,"corrected"))
        schemes={}
        for name,p in pred.items():
            est=p[selected]
            schemes[name]={}
            for kind,truth in vals.items():
                assert np.isfinite(truth).all()
                e=est-truth
                schemes[name][kind]=dict(rmse=float(np.sqrt(w@(e**2))),
                                         within_arm_rmse=float(np.sqrt(w@(center(e,blocks)**2))))
        contrasts=[]
        for idx in grouped(subset,("decision","horizon")):
            r=[subset[j] for j in idx]
            group=selected[idx]
            keys=get(r,xkey)>cut_value
            arm=get(r,"role")
            cells=[(arm==a)&(keys==k) for a in (0,1) for k in (False,True)]
            if min(m.sum() for m in cells)<3:
                continue
            def dd(x):
                return float(np.dot([1,-1,-1,1],[x[m].mean() for m in cells]))
            def pooled_contrast(x):
                return float(x[group][keys].mean()-x[group][~keys].mean())
            calculated={k:pooled_contrast(v) for k,v in branches.items()}
            truth=dd(get(r,"actual"))
            def allocation_error(q):
                return abs(truth)/4 if abs(q)<1e-12 else max(0.,-np.sign(q)*truth)/2
            contrasts.append(dict(decision=r[0]["decision"],horizon=r[0]["horizon"],
                              counts=[int(m.sum()) for m in cells],
                              raw=truth,author=dd(get(r,"corrected")),
                              placebo_per_day=dd(get(r,"placebo")),
                              predicted_matched={k:dd(x[group]) for k,x in pred.items()},
                              predicted_shared=calculated,
                              raw_ranking_regret={k:allocation_error(v) for k,v in calculated.items()}))
        half_a,half_b=(get(subset,k) for k in ("initial_even","initial_odd"))
        by[plate]=dict(models=schemes,contrasts=contrasts,n=len(subset),
                       predose_half_correlation=float(np.corrcoef(half_a,half_b)[0,1]))
    return dict(threshold=cut_value,by_plate=by)


def pipeline(args):
    data=load(args.serial/"panels/howard_trajectories.npz")
    train=[c for c in data if c.split=="train"]
    test=[c for c in data if c.split=="test"]
    listed=load_json(args.serial/"panels/manifest.json")["menus"]
    early=load_json(args.serial/"runs/frozen/summary.json")
    paired=load_json(args.serial/"runs/branch/summary.json")
    params=early["models"]["linear"]["config"]
    lines=early["lines"]
    trained=paired["fits"]["linear"]["coefficients"]
    training=[(m["plate"],m["decision"],m["on"][:-1],m["on"][-1],[(a,c) for c,a,_,_ in m["rows"]],"train",HOURS) for m in menus(train)]
    tree=Path("/root/autodl-tmp/lcw_culture30_20261203.n3DUWt/howard-tree.json")
    curves,_=match_arms(args.serial/"panels/howard_trajectories.npz",tree,args.shape/"results/correction/authors")
    author={}
    testing=[]
    for m in listed:
        depth=m["stop_pulses"]
        arms=[(len(c.pulse)-depth,c) for c in test if c.plate==m["plate"] and len(c.pulse) in (depth,depth+1)]
        redose=next(c.pulse for a,c in arms if a)
        testing.append((m["plate"],m["cut_h"],redose[:-1],redose[-1],arms,"test",HOURS))
        for count in (depth,depth+1):
            z=curves[m["plate"],count]
            wells=sorted(c.well for c in test if c.plate==m["plate"] and len(c.pulse)==count)
            for j,well in enumerate(wells):
                author[m["plate"],well]=(z["time"],np.log1p(z["corrected"][:,j]))
    more,corr,_=extra_panel(args.more_inputs)
    for d in (3,4):
        first=more[d+1][0]
        ready=[(i,c) for i in (0,1) for c in more[d+i]]
        testing.append(("GH1950",first.pulse[-1][0],first.pulse[:-1],first.pulse[-1],ready,"test",HOURS))
        for j in (d,d+1):
            for col,c in enumerate(more[j]):
                author[c.plate,c.well]=(c.time,corr[j][:,col])
    rtrain=collect(training,trained,params,lines,{})
    rtest=collect(testing,trained,params,lines,author)
    args.out.mkdir(exist_ok=True,parents=True)
    result={"training_windows":len(grouped(rtrain,("plate","decision","horizon"))),"fits":{},"evaluation":{}}
    saved, branch_saved, states_saved={},{},{}
    same_culture=[[dict(r,role=a) for r in rtest] for a in (0,1)]
    refs=np.array([r["reference"] for r in rtest])
    for budget in ("open","observed"):
        models={}
        models["flow"]=fit(rtrain,budget,TAUS,"flow")
        tau=models["flow"]["tau"] or np.inf
        models["prognostic"]=fit(rtrain,budget,[tau],"prognostic")
        models["direct"]=fit(rtrain,budget,[np.inf],"flow")
        models["direct_flexible"]=fit(rtrain,budget,[np.inf],"direct_flexible")
        forecasts={"base":np.array([r["base"] for r in rtest])}
        branches={"base":refs[:,1]-refs[:,0]}
        states_saved[budget]={}
        for n,m in models.items():
            kind="flow" if n=="direct" else n
            v=predict_states(rtest,budget,m["tau"] or np.inf)
            states_saved[budget][n]=v.tolist()
            features=feature(rtest,budget,m["tau"] or np.inf,kind,v)
            forecasts[n]=forecasts["base"]+features@np.asarray(m["coefficients"])
            arms=[feature(arm,budget,m["tau"] or np.inf,kind,v) for arm in same_culture]
            branches[n]=branches["base"]+(arms[1]-arms[0])@np.asarray(m["coefficients"])
            if n=="flow":
                swapped=features.copy()
                swapped_difference=branches["flow"]-branches["base"]
                for g in grouped(rtest,("plate","decision","horizon","role")):
                    g=g[np.argsort([rtest[j]["well"] for j in g])]
                    swapped[g,1]=np.roll(features[g,1],1)
                    swapped_difference[g]=np.roll(swapped_difference[g],1)
                forecasts["swap_interaction"]=forecasts["base"]+swapped@np.asarray(m["coefficients"])
                branches["swap_interaction"]=branches["base"]+swapped_difference
        result["fits"][budget]=models
        result["evaluation"][budget]=score(rtest,forecasts,branches,rtrain,budget)
        saved[budget]={name:v.tolist() for name,v in forecasts.items()}
        branch_saved[budget]={name:v.tolist() for name,v in branches.items()}
    (args.out/"scores.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    (args.out/"predictions.json").write_text(json.dumps(dict(rows=rtest,forecasts=saved,branches=branch_saved,
                                                          saved_states=states_saved),allow_nan=False)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("serial","shape","more_inputs","out"):
        p.add_argument(k,type=Path)
    pipeline(p.parse_args())
