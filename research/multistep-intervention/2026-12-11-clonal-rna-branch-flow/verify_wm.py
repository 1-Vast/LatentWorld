"""Replay frozen WM989 clone and route predictions directly from pseudobulk counts."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def equal(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-8,atol=2e-9,equal_nan=True)


def ridge(f,k,x):
    b=f[k+"_coef"]/f[k+"_scale"][:,None]
    return x@b+(f[k+"_y"]-f[k+"_x"]@b)


def gain_equation(f,key,x,y,w):
    equal(f[key+"_x"],np.zeros(x.shape[1]));equal(f[key+"_y"],np.zeros(y.shape[1]))
    sc=np.sqrt(w@x**2)
    sc[sc<1e-7]=1.
    equal(sc*np.sqrt(x.shape[1]),f[key+"_scale"])
    u=x/f[key+"_scale"]
    equal(u.T@(w[:,None]*(y-ridge(f,key,x))),.1*f[key+"_coef"])


def hashfile(p):
    with p.open("rb") as f:
        h=sha256()
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def raw_tables(args):
    with np.load(args.run/"units.npz",allow_pickle=False) as d:
        u=dict(d)
    group=pd.read_csv(args.groups,sep="\t")
    lib,clone,n=group.library.to_numpy(str),group.clone.to_numpy(str),group.n.to_numpy(int)
    genes=np.array(args.genes.read_text().splitlines())
    for key,val in (("library",lib),("clone",clone),("cell_count",n),("raw_gene_name",genes),("eligible",n>=2)):
        np.testing.assert_array_equal(u[key],val)
    order=sorted(set(clone),key=lambda k:sha256(k.encode()).digest())
    assignment={c:i%5 for i,c in enumerate(order)}
    split=np.array([assignment[c] for c in clone])
    np.testing.assert_array_equal(u["fold"],split)
    routes=json.loads(args.routes.read_text())
    assert set(sum(routes.values(),[]))=={"cistocis","cistococl2","cistodabtram","cocl2tocis","cocl2tococl2",
                                         "cocl2todabtram","dabtramtocis","dabtramtococl2"}
    source=np.flatnonzero((n>=2)&np.isin(lib,list(routes)))
    np.testing.assert_array_equal(u["source"],source)
    idx={(s,c):i for i,(s,c) in enumerate(zip(lib,clone)) if n[i]>=2}
    edges,triplets={},{}
    for first,rs in routes.items():
        src=source[lib[source]==first]
        for r in rs:
            edges[r]=np.array([(i,idx[r,clone[i]]) for i in src if (r,clone[i]) in idx],int).reshape(-1,2)
        for a,b in combinations(rs,2):
            triplets[a+"__"+b]=np.array([(i,idx[a,clone[i]],idx[b,clone[i]]) for i in src
                          if (a,clone[i]) in idx and (b,clone[i]) in idx],int).reshape(-1,3)
    x=sparse.load_npz(args.counts).tocsr().astype(float)
    assert x.shape==(len(lib),len(genes))
    depth=np.asarray(x.sum(1)).ravel()
    x.data=np.log1p(x.data*np.repeat(10000/depth,np.diff(x.indptr)))
    return lib,clone,genes,split,source,edges,triplets,x


def verify_fold(f,k,data,record):
    lib,clone,genes,split,source,edges,triplets,x=data
    tr=source[split[source]!=k]
    te=source[(split[source]==k)&np.isin(lib[source],lib[tr])]
    np.testing.assert_array_equal(f["train_source"],tr);np.testing.assert_array_equal(f["test_source"],te)
    np.testing.assert_array_equal(f["train_global_clones"],np.unique(clone[split!=k]))
    np.testing.assert_array_equal(f["test_global_clones"],np.unique(clone[split==k]))
    assert not set(clone[tr])&set(clone[te])
    groups,inv,num=np.unique(clone[tr],return_inverse=True,return_counts=True)
    w=1/(len(groups)*num[inv])
    rank=np.argsort(-np.asarray(x[tr].T@w).ravel(),kind="stable")[:80]
    np.testing.assert_array_equal(rank,f["abundance_order"])
    for key,indices in (("A",rank[:16:2]),("B",rank[1:16:2]),("target",rank[16:])):
        np.testing.assert_array_equal(f["genes_"+key],genes[indices])
    vals=x[:,rank].toarray()
    markerA,raw=vals[:,:16:2],vals[:,16:]
    mu=np.zeros_like(vals)
    donor=np.full(len(lib),-1,int)
    for first in np.unique(lib[tr]):
        mu[lib==first]=vals[tr[lib[tr]==first]].mean(0)
        equal(mu[tr[lib[tr]==first][0]],f["prefix_mean_"+first])
        ordered=sorted(te[lib[te]==first],key=lambda i:sha256(clone[i].encode()).digest())
        if len(ordered)>1:
            for h,r in enumerate(ordered):
                donor[r]=ordered[h-1]
    np.testing.assert_array_equal(donor[te],f["donor"])
    equal(markerA[te],f["observed_A"]);equal(vals[te,1:16:2],f["observed_B"])
    r=vals-mu
    a,b,g=r[:,:16:2],r[:,1:16:2],r[:,16:]
    gain_equation(f,"B_given_A",a[tr],b[tr],w)
    innovation=b-ridge(f,"B_given_A",a)
    C=(g[tr]*w[:,None]).T@g[tr]
    W=f["whitening"]
    equal(C,f["within_prefix_covariance"])
    equal(W@(C+max(.1*np.trace(C)/64,1e-8)*np.eye(64))@W,np.eye(64))
    static=W@(C@C)@W
    static/=max(1e-12,np.trace(static))
    equal(f["static_metric"],static)
    future=np.zeros_like(C)
    for ctx,rows in triplets.items():
        train=rows[split[rows[:,0]]!=k]
        np.testing.assert_array_equal(train,f[ctx+"_paired_train"])
        if len(train)>=2:
            src,j,h=train.T
            np.testing.assert_array_equal(src,f["constraint_sources_"+ctx])
            np.testing.assert_array_equal(train[:,1:],f["constraint_targets_"+ctx])
            u,v=raw[src],raw[j]-raw[h]
            cross=W@((u-u.mean(0)).T@(v-v.mean(0))/len(src))
            future+=cross@cross.T
    future/=max(1e-12,np.trace(future))
    equal(f["future_metric"],future)
    states={}
    for field,metric in (("plain",static),("branch",static+future)):
        P=f[field+"_basis"]
        equal(P.T@P,np.eye(4))
        # Compare subspaces, not the sign or ordering of eigenvectors.
        _,v=np.linalg.eigh(metric)
        q=np.linalg.qr(W@v[:,-4:])[0]
        equal(P@P.T,q@q.T)
        z=mu[te,16:]@P
        addA=ridge(f,field+"_gain_A",a)
        addB=ridge(f,field+"_gain_B",innovation)
        gain_equation(f,field+"_gain_A",a[tr],g[tr]@P,w)
        gain_equation(f,field+"_gain_B",innovation[tr],g[tr]@P-addA[tr],w)
        bysuffix=defaultdict(list)
        for libid,edge in edges.items():
            learn=edge[split[edge[:,0]]!=k]
            if len(learn)>=2:
                src,end=learn.T
                x0,x1=raw[src]@P,raw[end]@P
                x0,x1=x0-x0.mean(0),x1-x1.mean(0)
                bysuffix[libid.split("to")[1]].append([(x0*x1).mean(0),(x0**2).mean(0)])
        for suf,stats in bysuffix.items():
            cross,v0=np.mean(stats,axis=0)
            reg=max(.1*v0.mean(),1e-7)
            equal(np.clip((cross+reg/np.e)/(v0+reg),np.exp(-4),1.),f[field+"_rho_"+suf])
        own=z+addA[te]
        donors=donor[te]
        borrowed_A,borrowed_B=(np.full_like(z,np.nan) for _ in range(2))
        keep=donors>=0
        borrowed_A[keep]=z[keep]+addA[donors[keep]]
        borrowed_B[keep]=own[keep]+addB[donors[keep]]
        for info,state in (("0",z),("A",own),("AB",own+addB[te]),("swap_A",borrowed_A),("swap_B",borrowed_B)):
            label=field+"_"+info
            cut=mu[te,16:]+(state-z)@P.T
            equal(state,f[label+"_cut_z"]);equal(cut,f[label+"_cut_rna"])
            states[label]=(field,state,cut)
    rowpos={v:i for i,v in enumerate(te)}
    pred={}
    def errors(metric,ctx,label,clones,estimated,actual):
        for c,one,truth in zip(clones,estimated,actual):
            if np.isfinite(one).all():
                record[metric,ctx,label,str(c)].append(float(np.mean((one-truth)**2)))
    for route,rows in edges.items():
        train=rows[split[rows[:,0]]!=k]
        np.testing.assert_array_equal(train,f[route+"_train_rows"])
        if len(train)<2:
            continue
        test=rows[np.isin(rows[:,0],te)]
        np.testing.assert_array_equal(test,f[route+"_test_rows"])
        s,e=test.T
        pos=np.array([rowpos[i] for i in s],int)
        truth,change=raw[e],raw[e]-raw[s]
        equal(truth,f[route+"_truth"]);equal(change,f[route+"_change"])
        sx,sy=train.T
        train_targets=np.column_stack((raw[sy],raw[sy]-raw[sx]))
        common=np.broadcast_to(train_targets.mean(0),(len(s),128))
        methods={"common":np.hsplit(common,2),"zero_change":(np.full_like(truth,np.nan),np.zeros_like(truth))}
        for budget,v in (("A",markerA),("AB",vals[:,:16])):
            methods["direct_"+budget]=np.hsplit(ridge(f,route+"_direct_"+budget,v[s]),2)
        for label,(field,cut,cutrna) in states.items():
            P=f[field+"_basis"]
            rho=f[field+"_rho_"+route.split("to")[1]]
            assert np.all((rho>=np.exp(-4)) & (rho<=1))
            bias=f[field+"_"+route+"_shift"]
            mean=raw[sy].mean(0)
            equal(mean,f[field+"_"+route+"_target_rna"])
            equal(mean@P,f[field+"_"+route+"_target_z"])
            equal(mean@P-(raw[sx].mean(0)@P)*rho,bias)
            # If M(z)=rho*z+b then its continuous half step has intercept b/(1+sqrt(rho)).
            h=np.sqrt(rho)
            half=h*cut[pos]+bias/(1+h)
            terminal=h*half+bias/(1+h)
            equal(terminal,rho*cut[pos]+bias)
            equal(half,f[route+"_"+label+"_day14_z"]);equal(terminal,f[route+"_"+label+"_end_z"])
            end=mean+(terminal-mean@P)@P.T
            methods[label]=(end,end-cutrna[pos])
        for label,(end,dy) in methods.items():
            equal(end,f[route+"_"+label+"_endpoint"]);equal(dy,f[route+"_"+label+"_change"])
            pred[route,label]={row:v for row,v in zip(s,end)}
            errors("endpoint",route,label,clone[s],end,truth);errors("change",route,label,clone[s],dy,change)
    for ctx,rows in triplets.items():
        left,right=ctx.split("__")
        tridx=rows[split[rows[:,0]]!=k]
        test=rows[np.isin(rows[:,0],te)]
        np.testing.assert_array_equal(test,f[ctx+"_paired_test"])
        if len(tridx)<2 or not len(test):
            continue
        s,j,h=test.T
        truth=raw[j]-raw[h]
        mean=(raw[tridx[:,1]]-raw[tridx[:,2]]).mean(0)
        equal(truth,f[ctx+"_truth"]);equal(mean,f[ctx+"_training_pair_mean"])
        methods={"paired_common":np.broadcast_to(mean,truth.shape),"zero_contrast":np.zeros_like(truth)}
        for budget,v in (("A",markerA),("AB",vals[:,:16])):
            name="paired_direct_"+budget
            methods[name]=ridge(f,ctx+"_"+name,v[s])
        for libid,label in pred:
            if libid==left and label!="zero_change":
                methods[label]=np.array([pred[left,label][r]-pred[right,label][r] for r in s])
        for label,v in methods.items():
            equal(v,f[ctx+"_"+label+"_difference"])
            errors("branch",ctx,label,clone[s],v,truth)
            for i,j in combinations(range(len(s)),2):
                err=((v[i]-v[j])-(truth[i]-truth[j]))**2
                if np.isfinite(err).all():
                    for c in clone[s[[i,j]]]:
                        record["clone_by_branch",ctx,label,str(c)].append(float(err.mean()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("groups","counts","genes","routes","run"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    summary=json.loads((a.run/"summary.json").read_text())
    assert {k:hashfile(getattr(a,k)) for k in ("groups","counts","genes","routes")}==summary["sha256"]
    data=raw_tables(a)
    assert summary["supported_triplets"]=={k:len(v) for k,v in data[-2].items()}
    archive=sorted(a.run.glob("fold_*.npz"))
    assert len(archive)==5
    record=defaultdict(list)
    for k,path in enumerate(archive):
        with np.load(path,allow_pickle=False) as f:
            verify_fold(dict(f),k,data,record)
    unit=pd.DataFrame([(*k,np.mean(v)) for k,v in record.items()],columns=["metric","route","method","clone","mse"])
    source=pd.read_csv(a.run/"unit_losses.csv").groupby(["metric","route","method","clone"]).mse.mean()
    ours=unit.set_index(["metric","route","method","clone"]).mse.sort_index()
    pd.testing.assert_index_equal(ours.index,source.sort_index().index)
    equal(ours,source.sort_index())
    verified={}
    for (metric,method),frame in unit.groupby(["metric","method"]):
        byclone=frame.groupby("clone").mse.mean()
        byroute=frame.groupby("route").mse.mean()
        ref=summary["scores"][metric][method]
        equal(np.sqrt(byclone.mean()),ref["equal_clone_rmse"]);equal(np.sqrt(byroute.mean()),ref["equal_route_rmse"])
        for k,v in byroute.items():
            equal(np.sqrt(v),ref["by_route_rmse"][k])
        verified.setdefault(metric,{})[method]=float(np.sqrt(byclone.mean()))
    for metric,fields in summary["matched_swap"].items():
        for field,res in fields.items():
            frame=unit[unit.metric==metric].pivot(index=["route","clone"],columns="method",values="mse")
            cols=[field+"_AB",field+"_swap_B"]
            paired=frame[cols].dropna()
            assert len(paired)==res["clone_routes"]
            for name,v in paired.groupby("clone").mean().mean().items():
                equal(np.sqrt(v),res["equal_clone_rmse"][name])
    branch=unit[unit.metric=="branch"].pivot(index=["route","clone"],columns="method",values="mse")
    for name,res in summary["branch_gain_vs_paired_training_mean"].items():
        b=branch[[name,"paired_common"]].dropna().groupby("clone").mean().mean()
        equal(1-b[name]/b["paired_common"],res["relative_mse_reduction"])
    report=dict(verified=True,scope="Frozen-parameter mathematical replay, support and training-source checks. Intermediate day 14 is a model prediction; input RNA comes from a selected retrospective clone set.",
                source_sha256=summary["sha256"],script_sha256=hashfile(Path(__file__)),folds=len(archive),
                unique_metric_route_method_clone_units=len(unit),training_metric_and_top_subspaces_verified=True,
                supported_triplets=summary["supported_triplets"],equal_clone_rmse=verified)
    (a.run/"verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
