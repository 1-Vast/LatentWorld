"""Fit one readout to observed arm contrasts, controlling shared geometry."""

import argparse
import json
from pathlib import Path
from itertools import product

import numpy as np

from allocation import ALPHAS, PAIRS, aggregate, axis_frame, group_weight
from barcode_state import ACTIONS, inputs
from cross_assay import keys, main_folds, observations, state_for_fold, within
from verify_wm import raw_tables


METHODS = ("gdna", "frozen_direct", "frozen_flow", "direct_arm_quadratic", "static7", "query7", "raw16")


def make_pairs(obs):
    matrix = obs["pooled"]
    rows = [(i,a,b) for (a,b) in PAIRS
            for i in np.flatnonzero(np.isfinite(matrix[:,a]) & np.isfinite(matrix[:,b]))]
    cells, a, b = np.array(rows).T
    return cells, a, b


def features(info, pool, actual):
    baseline, frozen, raw, prefix, ended = info
    static, _ = axis_frame(raw,prefix,pool,actual,[])
    query, rank = axis_frame(raw,prefix,pool,actual,PAIRS)
    def repeat(z):
        return np.repeat(z[:,None,:],3,axis=1)
    b = repeat(baseline)
    return {
        "gdna": b, "frozen_direct": np.concatenate((b,repeat(frozen)),axis=2),
        "frozen_flow": np.concatenate((b,ended),axis=2),
        "direct_arm_quadratic": np.concatenate((b,repeat(frozen)),axis=2),
        "static7": np.concatenate((b,repeat(static)),axis=2),
        "query7": np.concatenate((b,repeat(query)),axis=2), "raw16": np.concatenate((b,repeat(raw)),axis=2),
    }, rank


def phi(all_input, cell, a,b,train,specific):
    train_arms = np.concatenate((all_input[cell[train],a[train]],all_input[cell[train],b[train]]))
    mu = train_arms.mean(0)
    scale = train_arms.std(0).clip(.02)
    z = (all_input-mu)/scale
    n = z.shape[2]
    i,j = np.triu_indices(n)
    linear = np.broadcast_to(np.eye(3),(len(z),3,3))
    interactions = (z[:,:,:,None]*linear[:,:,None,:]).reshape(len(z),3,-1)
    quadratic = z[:,:,i]*z[:,:,j]
    if specific:
        quadratic = (quadratic[:,:,:,None]*linear[:,:,None,:]).reshape(len(z),3,-1)
    cod = np.concatenate((linear, interactions,quadratic),axis=2)
    return cod[cell,a]-cod[cell,b]


def kernel_curve(x,y,grp,train,test):
    g = grp[train]
    w = group_weight(g)
    z, t = within(x[train],g), within(y[train],g)
    s = np.sqrt(w@z**2)
    s = np.where(s > 1e-10,s,1.)
    r = z/s*np.sqrt(w[:,None])
    u,sing,vt = np.linalg.svd(r,full_matrices=False)
    n = u.T@(t*np.sqrt(w))
    coef = (vt.T@((sing[:,None]*n[:,None])/(sing[:,None]**2+ALPHAS)))/s[:,None]
    total_df = np.sum(sing[:,None]**2/(sing[:,None]**2+ALPHAS),axis=0)
    return x[test]@coef,total_df


def joint(info, data, fold, pool, test, actual):
    cell,a,b = data
    y = actual[cell,a]-actual[cell,b]
    frame_group = [f"{p}/{aa}{bb}" for p,aa,bb in zip(info[3][cell],a,b)]
    group = np.array(frame_group)
    train = pool[cell]
    loss = {m:[] for m in METHODS}
    for k in np.unique(fold[cell[train]]):
        inside = pool&(fold!=k)
        where = inside[cell]
        valid = train&(fold[cell]==k)
        designs, _ = features(info,inside,actual)
        for name,value in designs.items():
            x = phi(value,cell,a,b,where,name=="direct_arm_quadratic")
            pred,_ = kernel_curve(x,y,group,where,valid)
            dv = within(pred-y[valid,None],group[valid])
            units = group_weight(group[valid])
            loss[name].append(units@dv**2)
    designs,n = features(info,pool,actual)
    output,tuning = {},{}
    for name,value in designs.items():
        j = np.argmin(np.mean(loss[name],axis=0))
        x = phi(value,cell,a,b,train,name=="direct_arm_quadratic")
        val,df=kernel_curve(x,y,group,train,test)
        output[name] = val[:,j]
        tuning[name] = {"df":float(df[j]),"alpha":float(ALPHAS[j])}
    return output,tuning,n


def check_cycles(cell,a,b,pred):
    groups = {}
    for i,c in enumerate(cell):
        groups.setdefault(c,{})[int(a[i]),int(b[i])] = i
    tested = 0
    maximum = 0.
    for q in groups.values():
        if len(q) != 3:
            continue
        for vals in pred.values():
            error=abs(vals[q[0,1]]+vals[q[1,2]]-vals[q[0,2]])
            maximum=max(maximum,float(error))
        tested+=1
    assert maximum < 1e-10
    return tested,maximum


def check_span(f):
    raw = np.random.default_rng(515).normal(size=(190,10))
    before = np.repeat(raw[:,None,:],3,axis=1)
    after = before.copy()
    for i,name in enumerate(ACTIONS):
        after[:,i,3:] = raw[:,3:]*f[f"branch_{name.lower()}_rho"]+f[f"branch_{name.lower()}_shift"]
    cases = np.repeat(np.arange(len(raw)),3)
    a,b = np.tile(PAIRS,(len(raw),1)).T
    train = cases < 170
    flexible = phi(before,cases,a,b,train,True)
    shared = phi(after,cases,a,b,train,False)
    change, _, rank, _ = np.linalg.lstsq(flexible[train],shared[train],rcond=1e-12)
    residual = float(abs(flexible[~train]@change-shared[~train]).max())
    assert residual < 1e-8
    return {"direct_train_rank":int(rank),"shared_to_direct_max_hold_error":residual}


def work(args):
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"predictions").mkdir(exist_ok=True)
    tb=inputs(args.cut,args.pooled)
    obs=observations(tb,args.pooled,args.primary)
    rna=raw_tables(args)
    fold,_=main_folds(rna,tb)
    clone,prefix=keys(tb)
    prefix_id=tb["prefixes"]
    base=np.c_[tb["start"],tb["cut"],np.log1p(tb["depths"].sum(1))]
    raw=tb["counts"].sum(1)
    raw=np.log1p(10000.*raw/raw.sum(1,keepdims=True))
    axis={n:i for i,n in enumerate(tb["genes"])}
    data=make_pairs(obs)
    cell,a,b=data
    blocks,cycles,errors,tuning,span=[],0,[],[],[]
    for p,k in product(range(3),range(5)):
        file=args.prior/"frozen"/ACTIONS[p]/f"fold_{k}.npz"
        with np.load(file,allow_pickle=False) as fa:
            state,_,chosen,_,_=state_for_fold(raw,prefix,axis,fa)
            end=np.stack([state*fa[f"branch_{v.lower()}_rho"]+fa[f"branch_{v.lower()}_shift"] for v in ACTIONS],axis=1)
            span.append(dict(prefix=ACTIONS[p],fold=k,**check_span(fa)))
        info=base,state,chosen,prefix,end
        for scope in ("clone","prefix_and_clone"):
            pool=fold!=k
            if scope=="prefix_and_clone":
                pool &= prefix_id!=p
            test=(fold[cell]==k)&(prefix_id[cell]==p)
            assert not set(clone[pool])&set(clone[cell[test]])
            pred,tune,n=joint(info,data,fold,pool,test,obs["pooled"])
            c,e=check_cycles(cell[test],a[test],b[test],pred)
            cycles+=c
            errors.append(e)
            tuning.append(dict(scope=scope,prefix=ACTIONS[p],fold=k,query_axes=n,hyper=tune))
            for aa,bb in PAIRS:
                use=(a[test]==aa)&(b[test]==bb)
                if not use.any():
                    continue
                pairs={}
                for view,v in obs.items():
                    y=(v[cell[test],a[test]]-v[cell[test],b[test]])[use]
                    if not np.isfinite(y).all():
                        continue
                    mse={}
                    for m,x in pred.items():
                        err=x[use]-y
                        mse[m]=float(np.mean((err-err.mean())**2))
                    pairs[view]=dict(scope=scope,prefix=ACTIONS[p],fold=k,pair=f"{ACTIONS[aa]}__{ACTIONS[bb]}",
                                     n=len(y),mse=mse)
                blocks.append(pairs)
            lab={f"actual_{h}":v[cell[test],a[test]]-v[cell[test],b[test]] for h,v in obs.items()}
            np.savez_compressed(args.out/"predictions"/f"{scope}-{p}-{k}.npz",**pred,**lab,
                                case=cell[test],a=a[test],b=b[test])
    scores,pairs=aggregate(blocks)
    receipt=dict(cycle_checks=cycles,max_cycle_error=max(errors),synthetic_span_checks=span,scores=scores,by_pair=pairs,
                 folds=blocks,trials=tuning)
    (args.out/"shared_scores.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("groups","counts","genes","routes","run","cut","pooled","primary","prior","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    work(parser.parse_args())
