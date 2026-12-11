"""Independent read-only model replay and source-only inner template score audit."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


TARGETS=("endpoint","change","branch","clone_by_branch")
LEVELS=("cis","cocl2","dabtram")


def hashfile(path):
    h=sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def equal(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-8,atol=2e-9)


def suffix(r):
    return str(r).split("to")[1]


def labels(counts,panel,source,end):
    x=counts[source][:,panel[16:]].toarray();y=counts[end][:,panel[16:]].toarray()
    return np.concatenate([y,y-x],axis=1)


def measures(routes,rows,residual,hidden):
    # Use actual clone-matched endpoints and orient according to the input route list.
    path=list(dict.fromkeys(routes))
    by={r:{row:i for i,row in enumerate(rows) if routes[i]==r} for r in path}
    for r in path:
        if hidden=="seen" or r==hidden:
            ix=np.array(list(by[r].values()),int)
            yield "endpoint",r,rows[ix],np.mean(residual[ix,:64]**2,axis=1)
            yield "change",r,rows[ix],np.mean(residual[ix,64:]**2,axis=1)
    for a,b in combinations(path,2):
        if a.split("to")[0]!=b.split("to")[0] or (hidden!="seen" and hidden not in (a,b)):
            continue
        shared=np.array(sorted(set(by[a])&set(by[b])),int)
        if not len(shared):
            continue
        delta=np.stack([residual[by[a][r],:64]-residual[by[b][r],:64] for r in shared])
        key=a+"__"+b
        yield "branch",key,shared,np.mean(delta**2,axis=1)
        if len(shared)>1:
            i,j=np.triu_indices(len(shared),1)
            e=np.mean((delta[i]-delta[j])**2,axis=1)
            yield "clone_by_branch",key,np.r_[shared[i],shared[j]],np.r_[e,e]


def modelblocks(first,second,m,add):
    f=np.array([[v==x for x in LEVELS] for v in first],float)
    s=np.array([[v==x for x in LEVELS] for v in second],float)
    blocks=[f,s]
    if not add:
        blocks.append(np.stack([f[:,i]*s[:,j] for i in range(3) for j in range(3)],axis=1))
    if m is not None:
        blocks.extend(np.concatenate([one[:,i,None]*m for i in range(3)],axis=1) for one in (f,s))
        blocks.append(m)
    return blocks


def independent_inner(f,k,held,clone,counts):
    cuts=f["outer_train_source"];s,e,route=f["train_source"],f["train_target"],f["train_route"]
    order=sorted(set(clone[cuts]),key=lambda c:sha256(c.encode()).digest())
    fold={c:i%3 for i,c in enumerate(order)}
    checks=defaultdict(list);clones=defaultdict(set);parts=defaultdict(set)
    route_order=list(dict.fromkeys(route))
    for v in range(3):
        nodes=cuts[[fold[c]!=v for c in clone[cuts]]]
        if len(set(clone[nodes]))<2:
            continue
        np.testing.assert_array_equal(f[f"inner{v}_source"],nodes)
        gs,idx,n=np.unique(clone[nodes],return_inverse=True,return_counts=True)
        w=1/(len(gs)*n[idx])
        panel=np.argsort(-np.asarray(counts[nodes].T@w).ravel(),kind="stable")[:80]
        np.testing.assert_array_equal(panel,f[f"inner{v}_panel"])
        y=labels(counts,panel,s,e)
        train=np.array([fold[c]!=v for c in clone[s]])
        for fake in (["seen"] if held=="seen" else route_order):
            allowed=[r for r in route_order if r!=fake and np.sum(train & (route==r))>=2]
            means={r:y[train&(route==r)].mean(0) for r in allowed}
            suf={suffix(r) for r in allowed}
            score_rows=(~train)&np.array([(r in allowed or r==fake) and suffix(r) in suf for r in route])
            if not score_rows.any():
                continue
            R=route[score_rows]; rows=s[score_rows]
            baseline=np.stack([np.mean([means[t] for t in allowed if suffix(t)==suffix(r)],axis=0) for r in R])
            for obj,_,ii,err in measures(R,rows,baseline-y[score_rows],fake):
                checks[obj].append(float(err.mean()))
                parts[obj].add(v);clones[obj].update(clone[ii])
    return checks,clones,parts


def audit_fold(f,g,stage,k,choices,lib,clone,assign,counts,records,tally):
    p=f["panel_index"]
    for name,key in (("panel_index","panel_index"),("outer_train_source","train_source"),("outer_test_source","test_source"),
                     ("train_source","train_start_rows"),("train_target","train_target_rows"),("train_route","train_route")):
        np.testing.assert_array_equal(f[name],g[key])
    s,e,r=f["train_source"],f["train_target"],f["train_route"]
    u,v,query=f["query_source"],f["query_target"],f["query_route"]
    assert np.all(assign[s]!=k) and np.all(assign[u]==k) and stage not in set(r)
    np.testing.assert_array_equal(clone[s],clone[e]);np.testing.assert_array_equal(clone[u],clone[v])
    np.testing.assert_array_equal(lib[e],r);np.testing.assert_array_equal(lib[v],query)
    truth=labels(counts,p,u,v);equal(f["truth"],truth)
    for q in dict.fromkeys(query):
        ix=query==q
        np.testing.assert_array_equal(g[q+"_test"],np.column_stack((u[ix],v[ix])))
        equal(g[q+"_truth"],truth[ix,:64]);equal(g[q+"_actual_change"],truth[ix,64:])
    y=labels(counts,p,s,e)
    means={q:y[r==q].mean(0) for q in set(r)}
    for q,x in means.items():
        equal(x,f["mean_"+q])
    suffix_means={suffix(q):np.mean([v for z,v in means.items() if suffix(z)==suffix(q)],axis=0) for q in means}
    for q,x in suffix_means.items():
        equal(x,f["suffix_"+q])
    common=np.stack([suffix_means[suffix(q)] for q in query])
    flat=np.broadcast_to(np.mean(list(means.values()),axis=0),truth.shape)
    equal(flat[0],f["flat_mean"])
    known=np.stack([means.get(q,suffix_means[suffix(q)]) for q in query])
    unique=np.unique(s)
    template={}
    for first in set(lib[unique]):
        template[first]=counts[unique[lib[unique]==first]][:,p[16:]].toarray().mean(0)
        equal(template[first],f["cut_template_"+first])
    default=counts[unique][:,p[16:]].toarray().mean(0);equal(default,f["global_cut_template"])
    persistence=np.column_stack((np.stack([template.get(q,default) for q in lib[u]]),np.zeros_like(truth[:,:64])))
    mark=counts[u][:,p[:16]].toarray()
    check,people,parts=independent_inner(f,k,stage,clone,counts)
    for budget,m in (("0",None),("A",mark[:,::2]),("AB",mark)):
        options={"suffix":common,"flat":flat,"persist":persistence}
        full={"route":known}
        for family,tag,markers,add in (("add","add",None,True),("joint","joint_"+budget,m,False)):
            blocks=modelblocks(lib[u],[suffix(q) for q in query],markers,add)
            x=np.column_stack([(b-f[tag+f"_mu{i}"])/f[tag+f"_sd{i}"] for i,b in enumerate(blocks)])
            for alpha in ("0.03","0.3"):
                full[family+"_"+alpha]=f[tag+"_bias"]+x@f[tag+"_"+alpha+"_coef"]
        for name,model in full.items():
            for lam in (.5,1.):
                options[name+"_mix"+str(lam)]=(1-lam)*common+lam*model
        selected={"suffix":common}
        for obj in TARGETS:
            detail=choices[budget+"_"+obj];loss=detail["candidate_mse"]
            assert len(people[obj])==detail["inner_clones"] and len(parts[obj])==detail["inner_clone_folds"]
            enough=len(people[obj])>=3 and len(parts[obj])>=2 and bool(loss)
            assert detail["fallback"]==(not enough)
            name=min(loss,key=loss.get) if enough else "suffix"
            assert name==detail["chosen"]==str(f[budget+"_choice_"+obj])
            if check[obj]:
                equal(np.mean(check[obj]),loss["suffix"])
                assert detail["validation_contexts"]==len(check[obj])
            else:
                assert detail["validation_contexts"]==0
            value=options[name]
            equal(value,f[budget+"_select_"+obj])
            selected["select_"+obj]=value
            tally["choices"]+=1;tally["fallbacks"]+=int(not enough)
        for selector,pred in selected.items():
            for obj,ctx,ids,err in measures(query,u,pred-truth,stage):
                for i,vv in zip(ids,err):
                    records[stage,k,obj,ctx,"direct_"+budget+"_"+selector,clone[i]].append(vv)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","strict","direct","counts"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    ref=json.loads((a.direct/"summary.json").read_text())
    choices=json.loads((a.direct/"selection.json").read_text())
    assert ref["input_sha256"]["counts"]==hashfile(a.counts)
    with np.load(a.run/"units.npz",allow_pickle=False) as u:
        lib,clone,assign=u["library"],u["clone"],u["fold"]
    counts=sparse.load_npz(a.counts).tocsr().astype(float)
    counts.data=np.log1p(counts.data*np.repeat(1e4/np.asarray(counts.sum(1)).ravel(),np.diff(counts.indptr)))
    files=sorted(a.direct.glob("*/fold_*.npz"))
    assert len(files)==45
    records=defaultdict(list);tally=Counter()
    for file in files:
        stage=file.parent.name;k=int(file.stem.split("_")[-1])
        with np.load(file,allow_pickle=False) as f, np.load(a.strict/stage/file.name,allow_pickle=False) as g:
            audit_fold(dict(f),g,stage,k,choices[stage+"/"+str(k)],lib,clone,assign,counts,records,tally)
    names=["held","fold","metric","route","method","clone"]
    df=pd.DataFrame([(*k,np.mean(v)) for k,v in records.items()],columns=names+["mse"])
    original=pd.read_csv(a.direct/"unit_losses.csv").groupby(names).mse.mean().sort_index()
    calc=df.set_index(names).mse.sort_index()
    pd.testing.assert_index_equal(original.index,calc.index);equal(original,calc)
    core={}
    for setting,g in (("seen",df[df.held=="seen"]),("globally_held_route",df[df.held!="seen"])):
        for (metric,method),rows in g.groupby(["metric","method"]):
            per=rows.groupby(["held","route","clone"]).mse.mean().groupby(["route","clone"]).mean()
            expected=ref[setting][metric][method]
            by=per.groupby("route").mean()
            rms=float(np.sqrt(per.groupby("clone").mean().mean()))
            equal(rms,expected["equal_clone_rmse"]);equal(np.sqrt(by.mean()),expected["equal_route_rmse"])
            for route,v in by.items():
                equal(np.sqrt(v),expected["by_route_rmse"][route])
            if method.endswith("select_"+metric):
                core.setdefault(setting,{}).setdefault(metric,{})[method]=rms
    report=dict(verified=True,folds=len(files),choices=tally["choices"],fallbacks=tally["fallbacks"],scores=core,
                metric_route_method_clone_fold_records=len(records),counts_sha256=ref["input_sha256"]["counts"],
                source_sha256=hashfile(Path(__file__)),
                scope="Replays all chosen outer predictions, all four metrics, all route/clone aggregations. Independently reconstructs inner training marker panels, allowed clone/route validation contexts, and complete suffix-template validation losses. Other candidates' inner objective values are audited against archived selection minima; their inner fits were not rerun.")
    (a.direct/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
