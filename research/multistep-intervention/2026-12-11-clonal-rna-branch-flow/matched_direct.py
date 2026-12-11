"""Nested selection of WM989 direct baselines at fixed 0/A/AB information budgets."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_wm as wm
import strict_flow as strict
from verify_wm import raw_tables


BUDGETS=("0","A","AB")
OBJECTIVES=("endpoint","change","branch","clone_by_branch")


def ridge_grid(train,query,y,w,alpha,save,tag):
    q=w[:,None]
    X=[];T=[]
    for i,(x,t) in enumerate(zip(train,query)):
        mu=w@x
        sd=np.sqrt(w@(x-mu)**2);sd[sd<1e-7]=1.
        sd*=np.sqrt(x.shape[1]*len(train))
        X.append((x-mu)/sd);T.append((t-mu)/sd)
        if save is not None:
            save[tag+f"_mu{i}"]=mu;save[tag+f"_sd{i}"]=sd
    x=np.column_stack(X);t=np.column_stack(T)
    ymean=w@y
    # Solve both regularizations through the same weighted, training-only singular system.
    u,s,vh=np.linalg.svd(np.sqrt(q)*x,full_matrices=False)
    cross=u.T@(np.sqrt(q)*(y-ymean))
    result={}
    for k in alpha:
        beta=vh.T@((s/(s*s+k))[:,None]*cross)
        result[str(k)]=ymean+t@beta
        if save is not None:
            save[tag+"_"+str(k)+"_coef"]=beta
    if save is not None:
        save[tag+"_bias"]=ymean
    return result


def gather(edges):
    return (np.concatenate([idx[:,0] for idx in edges.values()]),
            np.concatenate([idx[:,1] for idx in edges.values()]),
            np.concatenate([np.repeat(route,len(idx)) for route,idx in edges.items()]))


def make_candidates(data,train,tests,panel,save=None):
    lib,clone,_,_,_,_,_,counts=data
    train={r:x for r,x in train.items() if len(x)>=2}
    if not train:
        return None
    supported={r.split("to")[1] for r in train}
    tests={r:x for r,x in tests.items() if len(x) and r.split("to")[1] in supported}
    if not tests:
        return None
    s,e,route=gather(train)
    u,v,query=gather(tests)
    assert not set(clone[s])&set(clone[u])
    stage=np.array([r.split("to")[1] for r in route])
    suffix=np.array([r.split("to")[1] for r in query])
    levels=("cis","cocl2","dabtram")
    w=strict.balanced_route(route)
    training_nodes=np.unique(np.r_[s,e])
    measured=counts[training_nodes][:,panel].toarray()
    pos={row:i for i,row in enumerate(training_nodes)}
    cut=measured[[pos[i] for i in s]]
    end=measured[[pos[i] for i in e],16:]
    y=np.column_stack((end,end-cut[:,16:]))
    m=counts[u][:,panel[:16]].toarray()
    route_mean={r:y[route==r].mean(0) for r in train}
    suffix_mean={t:np.mean([x for r,x in route_mean.items() if r.split("to")[1]==t],axis=0) for t in supported}
    ref=np.stack([suffix_mean[t] for t in suffix])
    flat=np.broadcast_to(w@y,ref.shape)
    known=np.stack([route_mean.get(r,suffix_mean[t]) for r,t in zip(query,suffix)])
    prefix_cut={}
    unique_source=np.unique(s)
    for p in set(lib[s]):
        nodes=unique_source[lib[unique_source]==p]
        prefix_cut[p]=measured[[pos[i] for i in nodes],16:].mean(0)
    global_cut=measured[[pos[i] for i in unique_source],16:].mean(0)
    persist=np.column_stack((np.stack([prefix_cut.get(p,global_cut) for p in lib[u]]),np.zeros((len(u),64))))
    if save is not None:
        save.update(train_source=s,train_target=e,train_route=route,query_source=u,query_target=v,
                    query_route=query,flat_mean=w@y)
        save.update({"mean_"+r:x for r,x in route_mean.items()})
        save.update({"suffix_"+t:x for t,x in suffix_mean.items()})
        save.update({"cut_template_"+p:x for p,x in prefix_cut.items()});save["global_cut_template"]=global_cut
    add=ridge_grid(strict.design(lib[s],stage,None,levels,True),
                   strict.design(lib[u],suffix,None,levels,True),y,w,(.03,.3),save,"add")
    candidates={}
    for budget in BUDGETS:
        xt,xtest={"0":(None,None),"A":(cut[:,:16:2],m[:,::2]),"AB":(cut[:,:16],m)}[budget]
        full=ridge_grid(strict.design(lib[s],stage,xt,levels,False),
                        strict.design(lib[u],suffix,xtest,levels,False),y,w,(.03,.3),save,"joint_"+budget)
        methods={"suffix":ref,"flat":flat,"persist":persist}
        for name,val in {"route":known,**{"add_"+k:v for k,v in add.items()},
                **{"joint_"+k:v for k,v in full.items()}}.items():
            for mix in (.5,1.):
                methods[name+"_mix"+str(mix)]=ref+mix*(val-ref)
        candidates[budget]=methods
    # Query outcomes are read after constructing every candidate prediction.
    gt=counts[v][:,panel[16:]].toarray()
    truth=np.column_stack((gt,gt-counts[u][:,panel[16:]].toarray()))
    return candidates,u,v,query,truth


def contexts(u,query,truth,held):
    specs=[]
    for r in sorted(set(query)):
        if held!="seen" and held!=r:
            continue
        idx=np.flatnonzero(query==r)
        for name,sl in (("endpoint",slice(0,64)),("change",slice(64,None))):
            specs.append((name,r,u[idx],idx,None,None,sl,truth[idx,sl]))
    for a,b in combinations(dict.fromkeys(query),2):
        if a.split("to")[0]!=b.split("to")[0] or (held!="seen" and held not in (a,b)):
            continue
        ia,ib=np.flatnonzero(query==a),np.flatnonzero(query==b)
        s,left,right=np.intersect1d(u[ia],u[ib],return_indices=True)
        if not len(s):
            continue
        x,y=ia[left],ib[right]
        v=truth[x,:64]-truth[y,:64]
        specs.append(("branch",a+"__"+b,s,x,y,None,slice(0,64),v))
        if len(s)>=2:
            i,j=np.triu_indices(len(s),1)
            specs.append(("clone_by_branch",a+"__"+b,s,x,y,(i,j),slice(0,64),v[i]-v[j]))
    return specs


def evaluate(v,spec):
    _,_,rows,x,y,pair,sl,truth=spec
    value=v[x,sl]
    if y is not None:
        value=value-v[y,sl]
    if pair is not None:
        i,j=pair
        e=((value[i]-value[j]-truth)**2).mean(1)
        return np.r_[rows[i],rows[j]],np.r_[e,e]
    return rows,((value-truth)**2).mean(1)


def panel_rank(counts,tr,clone):
    return np.argsort(-np.asarray(counts[tr].T@wm.unit_weights(clone[tr])).ravel(),kind="stable")[:80]


def nested(data,outer_rows,outer_edges,held,store):
    _,clone,_,_,_,_,_,counts=data
    names=sorted(set(clone[outer_rows]),key=lambda x:sha256(x.encode()).digest())
    folds={c:i%3 for i,c in enumerate(names)}
    score=defaultdict(list);support=defaultdict(set);splits=defaultdict(set)
    for inner in range(3):
        kept=np.array([folds[c]!=inner for c in clone[outer_rows]])
        train_cuts=outer_rows[kept]; kept_clones=set(clone[train_cuts])
        if len(kept_clones)<2:
            continue
        panel=panel_rank(counts,train_cuts,clone)
        store[f"inner{inner}_panel"]=panel;store[f"inner{inner}_source"]=train_cuts
        train={r:e[np.isin(clone[e[:,0]],list(kept_clones))] for r,e in outer_edges.items()}
        val={r:e[~np.isin(clone[e[:,0]],list(kept_clones))] for r,e in outer_edges.items()}
        for hidden in (["seen"] if held=="seen" else list(outer_edges)):
            # Simulate the external route and clone exclusions strictly inside the outer training rows.
            allowed={r:e for r,e in train.items() if r!=hidden and len(e)>=2}
            if hidden=="seen":
                eligible={r:e for r,e in val.items() if r in allowed}
            else:
                eligible={r:e for r,e in val.items() if r==hidden or r in allowed}
            batch=make_candidates(data,allowed,eligible,panel)
            if batch is None:
                continue
            candidates,u,_,routes,truth=batch
            specs=contexts(u,routes,truth,hidden)
            for budget,methods in candidates.items():
                for ctx in specs:
                    obj,route,rows=ctx[:3]
                    if budget=="0":
                        support[obj].update(clone[rows]);splits[obj].add(inner)
                    for name,v in methods.items():
                        _,err=evaluate(v,ctx)
                        # Within an inner fold and validation route (or pair), every clone has equal weight.
                        # Complete within-context double-difference enumeration gives equal counts per clone.
                        score[budget,obj,name].append(float(err.mean()))
    chosen={};info={}
    for budget in BUDGETS:
        for obj in OBJECTIVES:
            losses={m:float(np.mean(v)) for (b,o,m),v in score.items() if b==budget and o==obj and v}
            sufficient=len(support[obj])>=3 and len(splits[obj])>=2 and bool(losses)
            # Insert order gives the suffix-common template priority in an exact tie.
            method=min(losses,key=losses.get) if sufficient else "suffix"
            chosen[budget,obj]=method
            info[budget+"_"+obj]=dict(chosen=method,inner_clones=len(support[obj]),
                inner_clone_folds=len(splits[obj]),validation_contexts=len(score.get((budget,obj,method),[])),
                candidate_mse=losses,fallback=not sufficient)
    return chosen,info


def full_fold(data,held,k,args,records,choices):
    lib,clone,_,split,source,edges,_,counts=data
    with np.load(args.strict/held/f"fold_{k}.npz",allow_pickle=False) as f:
        outer_rows=f["train_source"];panel=f["panel_index"];test_source=f["test_source"]
        rsource,rtarget,route=f["train_start_rows"],f["train_target_rows"],f["train_route"]
    np.testing.assert_array_equal(outer_rows,source[split[source]!=k])
    np.testing.assert_array_equal(panel,panel_rank(counts,outer_rows,clone))
    assert held not in set(route) and not set(clone[outer_rows])&set(clone[test_source])
    train={r:np.column_stack((rsource[route==r],rtarget[route==r])) for r in dict.fromkeys(route)}
    for r,e in train.items():
        np.testing.assert_array_equal(edges[r][split[edges[r][:,0]]!=k],e)
    test={r:e[np.isin(e[:,0],test_source)] for r,e in edges.items()}
    save=dict(panel_index=panel,outer_train_source=outer_rows,outer_test_source=test_source)
    picked,detail=nested(data,outer_rows,train,held,save)
    choices[held+"/"+str(k)]=detail
    result=make_candidates(data,train,test,panel,save)
    if result is None:
        raise ValueError("No test queries supported in the frozen strict fold")
    candidates,u,v,routes,truth=result
    specs=contexts(u,routes,truth,held)
    save["truth"]=truth
    for budget,methods in candidates.items():
        selected={}
        for obj in OBJECTIVES:
            name=picked[budget,obj]
            selected["select_"+obj]=methods[name]
            save[budget+"_select_"+obj]=methods[name]
            save[budget+"_choice_"+obj]=np.array(name)
        selected["suffix"]=methods["suffix"]
        for selector,value in selected.items():
            label="direct_"+budget+"_"+selector
            for spec in specs:
                obj,context=spec[:2]
                rows,mse=evaluate(value,spec)
                for i,err in zip(rows,mse):
                    records.append((held,k,obj,context,label,clone[i],float(err)))
    folder=args.out/held;folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/f"fold_{k}.npz",**save)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("groups","counts","genes","routes","run","strict","out"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    if args.out.resolve() in (args.strict.resolve(),args.run.resolve()):
        raise ValueError("Choose a separate direct-baseline output directory.")
    meta=json.loads((args.strict/"summary.json").read_text())
    assert meta["raw_sha256"]=={k:wm.fingerprint(getattr(args,k)) for k in ("groups","counts","genes","routes")}
    args.out.mkdir(parents=True,exist_ok=True)
    data=raw_tables(args)
    losses=[];choices={}
    for held in ["seen",*data[5]]:
        for k in range(5):
            full_fold(data,held,k,args,losses,choices)
        print(held,flush=True)
    df=pd.DataFrame(losses,columns=["held","fold","metric","route","method","clone","mse"])
    df.to_csv(args.out/"unit_losses.csv",index=False)
    (args.out/"selection.json").write_text(json.dumps(choices,indent=2,allow_nan=False)+"\n",encoding="utf8")
    report=dict(input_sha256=meta["raw_sha256"],script_sha256=wm.fingerprint(Path(__file__)),
                selection="Three inner global clone groups. For unseen combinations additionally exclude one allowed route per inner fit. Rank 80 genes from inner training cut only. Equal weight for each supported split and validation path/pair context. At least three unique validation clones in two inner groups; otherwise use training same-suffix common response. No test-based decisions.",
                candidates="Flat or same-suffix template; unchanged training prefix cut and zero change; seen exact route mean (otherwise suffix template); additive first+suffix ridge; first/suffix/pair/marker/first x marker/suffix x marker ridge. Penalty 0.03 or 0.3. Shrink each increment toward suffix template by 0.5 or 1. Per-sample logCP10k, features scaled on fitting rows, outputs in native RNA units.",
                interpretation="Each select_* uses one frozen predictor for all metrics. Compare the predeclared metric-specific selector to a model on that metric, and retain select_branch across all metrics to evaluate reusability. Methods with 0/A/AB labels are allowed to select templates that ignore observed markers.",
                seen=strict.metrics(df[df.held=="seen"]),globally_held_route=strict.metrics(df[df.held!="seen"]))
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
