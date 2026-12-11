"""Prospective week-three rechallenge and week-four withdrawal from a common week-one cut."""
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd

EARLY = ("V600E_LGX", "Week_1", "Week_2_continuous", "Week_2_Intermittent_DrugOff")
LATE = {
    "C3": "Week_3_continuous", "I3": "Week_3_Intermittent_DrugOn",
    "C4": "Week_4_continuous", "I4": "Week_4_Intermittent_DrugOff",
}
GAP = (168 - 20) / 168


def factor(r, dt):
    if r == 1.:
        return dt
    return np.expm1(dt*np.log(r)) / np.expm1(np.log(r))


def space_response(x):
    _, values, v = np.linalg.svd(x, full_matrices=False)
    if values[2] < 1e-8:
        raise ValueError("Three calibrated mean changes are required")
    return v[:3].T


def ridge(x, y):
    """Ridge in raw centered log-expression units with scale relative to total variance."""
    xx = x.T @ x
    return np.linalg.solve(xx + (.1*np.trace(xx)/len(xx)+1e-8)*np.eye(len(xx)), x.T@y)


def fit_field(z, projectors, fixed=None):
    x0,x1,c2,i2=z
    k=len(x0)
    rates=[]
    offsets=[np.zeros(k),np.zeros(k)]
    for P in projectors:
        a,b,c=(x0@P,x1@P,c2@P)
        size=np.sum((b-a)**2+(c-b)**2)
        options = np.linspace(.02,1.,99) if fixed is None else (fixed,)
        def loss(rate):
            h=factor(rate,GAP)
            bon=(h*(b-rate**GAP*a)+c-rate*b)/(h*h+1.)
            return np.sum((rate**GAP*a+h*bon-b)**2+(rate*b+bon-c)**2)+.05*size*(rate-.5)**2,bon
        r=min(options,key=lambda v:loss(v)[0])
        rates.append(r)
        offsets[1] += loss(r)[1]
        offsets[0] += (i2-r*x1)@P
    def push(s,action,dt=1.):
        return sum(r**dt*(s@P)+factor(r,dt)*(offsets[action]@P)
                   for r,P in zip(rates,projectors))
    return push, np.asarray(rates),np.stack(offsets)


def join_symbols(symbols, frozen):
    counts=Counter(symbols)
    lookup={gene:i for i,gene in enumerate(symbols) if counts[gene]==1 and gene}
    def indices(names):
        take=[j for j,s in enumerate(names) if s in lookup]
        return np.array([lookup[names[j]] for j in take],int),np.array(take,int)
    score,take=indices(frozen["targets"])
    markers,_=indices(list(frozen["panel_A"])+list(frozen["panel_B"]))
    n_a=len(indices(frozen["panel_A"])[0])
    return score,take,markers,n_a


def fold(sf,rep,data,frozen,out):
    title,reps,symbols,expr=data
    cond=np.array([n.rsplit("_rep_",1)[0] for n in title])
    tr=(reps!=rep)&np.isin(cond,EARLY)
    def get(name,sel):
        return np.flatnonzero((cond==name)&sel)
    score,take,markers,n_a=join_symbols(symbols,frozen)
    if min(len(score),len(markers),n_a)<3:
        raise ValueError("Insufficient overlap with source fold")
    X=expr[:,score]
    M=expr[:,markers]
    train=[get(c,tr) for c in EARLY]
    center=np.stack([X[i].mean(0) for i in train])
    mcenter=M[train[1]].mean(0)
    mu=center[1]
    anchored=center-mu
    S=space_response(anchored)
    rng=np.random.default_rng(12011+sf)
    bases={"response3":S, "frozen3":np.linalg.qr(frozen["mean_basis"][take])[0],
           "frozen7":np.linalg.qr(frozen["branch_decoder"][take])[0],
           "random3":np.linalg.qr(rng.normal(size=(len(mu),3)))[0],
           "full":np.eye(len(mu))}
    held=reps==rep
    x0id=get(EARLY[0],held).item()
    cut1id=get(EARLY[1],held).item()
    cut2ids=[get(c,held).item() for c in EARLY[2:]]
    tests={k:get(c,held) for k,c in LATE.items()}
    archive=dict(score=score,marker=markers,n_a=n_a,train_rows=np.flatnonzero(tr),mean_early=center,
                 target=symbols[score],early_labels=np.array(EARLY),score_mean=mu,marker_mean=mcenter,
                 cut1_row=cut1id,start_row=x0id,cut2_rows=cut2ids)
    rows=[]
    def emit(method,budget,pred,cut1,cut2):
        key=method+"__"+budget
        archive[key+"_cut1"]=cut1
        archive[key+"_cut2"]=np.stack(cut2)
        for end,v in pred.items():
            archive[key+"_"+end]=v
        for w in (3,4):
            for j,a in enumerate(("C","I")):
                end=a+str(w)
                if not len(tests[end]):
                    continue
                truth=X[tests[end].item()]
                errs={"endpoint":pred[end]-truth,
                      "change_after_week1":(pred[end]-cut1)-(truth-X[cut1id]),
                      "change_after_week2":(pred[end]-cut2[j])-(truth-X[cut2ids[j]])}
                for metric,e in errs.items():
                    rows.append((sf,rep,w,a,metric,method,budget,np.mean(e**2)))
            c,i="C"+str(w),"I"+str(w)
            if len(tests[c]) and len(tests[i]):
                truth=X[tests[c].item()]-X[tests[i].item()]
                e=(pred[c]-pred[i])-truth
                rows.append((sf,rep,w,"pair","branch",method,budget,np.mean(e**2)))
    for basis,D in bases.items():
        k=D.shape[1]
        z=anchored@D
        delta=z[2]-z[3]
        if np.linalg.norm(delta)<1e-10: raise ValueError("Training branch has zero contrast")
        direction=delta/np.linalg.norm(delta)
        static=np.linalg.svd((X[tr]-mu)@D,full_matrices=False)[2][0]
        random=rng.normal(size=k);random/=np.linalg.norm(random)
        I=np.eye(k)
        models={"isotropic":([I],None),
                "future_axis":([np.outer(direction,direction),I-np.outer(direction,direction)],None)}
        if basis=="response3":
            for name,axis in (("static_axis",static),("random_axis",random)):
                P=np.outer(axis,axis);models[name]=([P,I-P],None)
            models["fixed_half"]=([I],.5)
            models["unit_retention"]=([I],1.)
        if basis=="full":
            models={"isotropic":models["isotropic"]}
        observed=(X[tr]-mu)@D
        scaled_m=M[tr]-mcenter
        archive[basis+"_D"]=D
        H=ridge(observed,scaled_m)
        gains={n:ridge(scaled_m[:,:n],observed) for n in (n_a,len(markers))}
        def update(s,row,n):
            residual=M[row,:n]-mcenter[:n]-(s@H)[:n]
            return s+residual@gains[n]
        for name,(projs,fix) in models.items():
            model=basis+"_"+name
            push,rates,bias=fit_field(z,projs,fix)
            archive[model+"_rates"]=rates;archive[model+"_bias"]=bias
            archive[model+"_projectors"]=np.stack(projs)
            archive[basis+"_H"]=H
            for n,g in gains.items(): archive[basis+f"_gain{n}"]=g
            start=(X[x0id]-mu)@D
            cut=push(start,1,GAP)
            np.testing.assert_allclose(push(push(start,1,GAP/2),1,GAP/2),cut,atol=2e-10)
            for budget in ("open","cut1_A","cut1_AB","cut2_A","cut2_AB","swap_history","swap_increment","swap_cut2_AB"):
                n=n_a if budget.endswith("_A") else len(markers)
                first=update(cut,cut1id,n) if budget.startswith("cut1") else cut
                s2=[push(first,1),push(first,0)]
                if budget=="swap_history":
                    s2=s2[::-1]
                if budget=="swap_increment":
                    other=get(EARLY[0],(reps==(rep%3+1))).item()
                    # Exchange just the measured early individual deviation, retain prefix/group mean.
                    other_cut=push((X[other]-mu)@D,1,GAP)
                    s2=[push(first+(other_cut-cut),a) for a in (1,0)]
                if budget.startswith("cut2") or budget=="swap_cut2_AB":
                    for j in range(2):
                        iid=cut2ids[j] if budget!="swap_cut2_AB" else get(EARLY[2+j],reps==(rep%3+1)).item()
                        s2[j]=update(s2[j],iid,n)
                p3=[push(v,1) for v in s2]
                p4=[push(p3[0],1),push(p3[1],0)]
                pred={key:mu+v@D.T for key,v in zip(("C3","I3","C4","I4"),[*p3,*p4])}
                emit(model,budget,pred,mu+first@D.T,[mu+v@D.T for v in s2])
                if budget=="open":
                    archive[model+"_saved_cut2_z"]=np.stack(s2)
                    archive[model+"_saved_cut1_z"]=first
                    # Same future action on both paths at week 3; no action offset survives the contrast.
                    expected=sum(r*((s2[0]-s2[1])@P) for r,P in zip(rates,projs))
                    np.testing.assert_allclose(pred["C3"]-pred["I3"],expected@D.T,atol=2e-10)
    # Full-gene direct summaries. All three use only data through week two for fitting.
    raw_start=X[x0id]+(center[1]-center[0]);dc,di=center[2]-center[1],center[3]-center[1]
    for method in ("last_action","additive","carry_history","forget_history"):
        cuts=[raw_start+dc,raw_start+di]
        if method=="last_action": p=[center[2],center[2],center[2],center[3]]
        if method=="additive": p=[cuts[0]+dc,cuts[1]+dc,cuts[0]+2*dc,cuts[1]+dc+di]
        if method=="carry_history": p=[cuts[0],cuts[1],cuts[0],cuts[1]]
        if method=="forget_history": p=[raw_start]*4
        emit(method,"open",dict(zip(("C3","I3","C4","I4"),p)),raw_start,cuts)
    # Direct path predictor with all-gene response templates fit separately on the first
    # observed branch. All future query inputs are evaluated in one expression.
    marker_refs=np.stack([M[i].mean(0) for i in train])
    marker_start=M[x0id]+marker_refs[1]-marker_refs[0]
    regress={n:ridge((M[tr]-mcenter)[:,:n],X[tr]-mu) for n in (n_a,len(markers))}
    for r in (0.,.5,1.):
        for budget in ("open","cut1_A","cut1_AB","cut2_A","cut2_AB"):
            n=n_a if budget.endswith("_A") else len(markers)
            y1=raw_start.copy()
            if budget.startswith("cut1"):
                y1+=(M[cut1id,:n]-marker_start[:n])@regress[n]
            y2=[];y3=[];y4=[]
            for j in range(2):
                early=center[2+j]-mu
                base=center[2+j]+r*(y1-mu)
                adjustment=np.zeros_like(mu)
                if budget.startswith("cut2"):
                    mhat=marker_refs[2+j]+r*(marker_start-mcenter)
                    adjustment=(M[cut2ids[j],:n]-mhat[:n])@regress[n]
                y2.append(base+adjustment)
                y3.append(center[2]+r*(early+adjustment)+r*r*(y1-mu))
                y4.append(center[2+j]+r*dc+r*r*(early+adjustment)+r**3*(y1-mu))
            emit("direct_r"+str(r),budget,dict(zip(("C3","I3","C4","I4"),[*y3,*y4])),y1,y2)
    np.savez_compressed(out/f"source{sf}_rep{rep}.npz",**archive)
    return rows


def main(args):
    with np.load(args.panel) as panel:
        data=(panel["title"],panel["rep"],panel["gene_symbol"],panel["log_cpm"])
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for sf in range(5):
        with np.load(args.source/f"fold_{sf}.npz") as frozen:
            for rep in (1,2,3):
                rows.extend(fold(sf,rep,data,frozen,args.out))
    df=pd.DataFrame(rows,columns=["source_fold","rep","week","arm","metric","method","budget","mse"])
    df.to_csv(args.out/"unit_losses.csv",index=False)
    report={}
    for (sf,w,m,method,b),g in df.groupby(["source_fold","week","metric","method","budget"]):
        k=f"{sf}/{w}/{m}/{method}/{b}"
        report[k]={"rmse":float(np.sqrt(g.groupby("rep").mse.mean().mean())),
                   "by_rep_rmse":{str(i):float(np.sqrt(v)) for i,v in g.groupby("rep").mse.mean().items()}}
    (args.out/"scores.json").write_text(json.dumps(report,separators=(",",":"),allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("source","panel","out"): parser.add_argument("--"+n,type=Path,required=True)
    main(parser.parse_args())
