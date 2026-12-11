"""Score WM989 clone-state forecasts against six empirical single-cell CDF readouts."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse

import clone_transfer as ct


def monotone(x):
    """Least-squares isotonic projection on each ordered triple, bounded to [0,1]."""
    y=x.reshape(-1,2,3)
    out=np.empty_like(y)
    for k in range(3):
        out[:,:,k]=np.maximum.reduce([np.minimum.reduce([y[:,:,i:j+1].mean(2)
                            for j in range(k,3)]) for i in range(k+1)])
    return np.clip(out.reshape(x.shape),0.,1.)


def fit_map(x,y,weights):
    mx,my=weights@x,weights@y
    coef=ct.slope(x-mx,y-my,weights)
    return coef,my-mx@coef


def marker_design(a,budget,w,first,suffix):
    levels=w["levels"]
    prefix=np.searchsorted(levels,first)
    actions=np.searchsorted(levels,suffix)
    eye=np.eye(len(levels))
    initial,after=eye[prefix],eye[actions]
    features=[initial,after]
    if budget:
        cols=np.arange(0,16,2) if budget==8 else np.arange(16)
        scales=np.empty(16)
        scales[::2],scales[1::2]=w["scale_a"],w["scale_b"]
        change=(a[:,cols]-w["means"][prefix][:,cols])/scales[cols]
        features.extend((change,(after[:,:,None]*change[:,None,:]).reshape(len(a),-1)))
    return np.column_stack(features)


def cell_data(root,legacy):
    sys.path.insert(0,str(legacy.resolve()))
    from make_halves import assign,load_cells
    from future_cdf import train_readouts,grouped_half
    groups=pd.read_csv(root/"groups.tsv",sep="\t",dtype={"library":str,"clone":str})
    cells=pd.read_csv(root/"cells.tsv",sep="\t",dtype={"library":str,"clone":str,"cell_id":str})
    genes=np.array((root/"genes.txt").read_text(encoding="utf-8-sig").splitlines())
    keys={key:j for j,key in enumerate(zip(groups.library,groups.clone))}
    if len(keys)!=len(groups) or not cells.cell_id.is_unique or len(set(genes))!=len(genes):
        raise ValueError("Cell, group or gene identities are not unique")
    group=np.array([keys[key] for key in zip(cells.library,cells.clone)])
    n=np.bincount(group,minlength=len(groups))
    np.testing.assert_array_equal(n,groups.n.to_numpy(int))
    if min(n)==0:
        raise ValueError("Empty registered cell population")
    members=[[] for _ in groups.index]
    for row,j in enumerate(group):
        members[j].append(row)
    side=assign(members,cells.cell_id.tolist(),0)
    counts=load_cells(root,len(cells),len(genes))
    depth=np.asarray(counts.sum(1)).ravel()
    if min(depth)<=0:
        raise ValueError("Empty cell count vector")
    indicator=sparse.csr_matrix((np.ones(len(group),np.int64),(group,np.arange(len(group)))),
                                 shape=(len(groups),len(group)))
    bulk_depth=np.bincount(group,weights=depth,minlength=len(n))
    def assay(panel,train):
        raw=counts[:,panel].toarray().astype(float)
        bulk=np.log1p(1e4*(indicator@raw)/bulk_depth[:,None])
        single=np.log1p(1e4*raw[:,16:]/depth[:,None])
        bits,axes,thresholds,center=train_readouts(single,group,train)
        population=(indicator@bits.astype(float))/n[:,None]
        half=grouped_half(bits,group,side,len(n))
        return bulk,population,half,axes,thresholds,center
    return groups.library.to_numpy(str),groups.clone.to_numpy(str),genes,n,assay


def analyze(f,held,k,lib,clones,genes,n,data,folder,rows,noise,coverage):
    tr,te,rs,re,rt=(f[key] for key in ("train_source","test_source","train_start","train_end","route"))
    if set(clones[te])&set(clones[np.r_[tr,re]]) or held in lib[re] or not np.isin(rs,tr).all():
        raise ValueError("Held route or clone in training examples")
    if not np.isin(lib[tr],f["levels"]).all() or np.intersect1d(tr,re).size:
        raise ValueError("Training readout axes include a cell population beyond the cut")
    np.testing.assert_array_equal(clones[te],f["test_clone"])
    np.testing.assert_array_equal(lib[te],f["test_prefix"])
    np.testing.assert_array_equal(rt,lib[re])
    np.testing.assert_array_equal(genes[f["panel"][16:]],f["targets"])
    bulk,pop,half,axes,bins,center=data
    np.testing.assert_allclose(bulk[te,:16],f["observed_panel"],atol=1e-7)
    for j,prefix in enumerate(f["levels"]):
        np.testing.assert_allclose(bulk[tr[lib[tr]==prefix]].mean(0),f["means"][j],atol=1e-7)
    endpoint_z=(bulk[re,16:]-f["center"])@f["basis"]
    weights=ct.balanced(rt)
    reader,bias=fit_map(endpoint_z,pop[re],weights)
    levels=f["levels"]
    suffix=np.array([r.split("to")[1] for r in rt])
    templates={a:ct.balanced(rt[suffix==a])@pop[re[suffix==a]] for a in np.unique(suffix)}
    stored=dict(axes=axes,thresholds=bins,cell_center=center,score_gene=f["targets"],panel=f["panel"],
                train_cut=tr,test_cut=te,train_start=rs,train_end=re,train_route=rt,empirical_cdf=pop,
                half_cdf=half,counts=n,reader=reader,bias=bias,training_endpoint_z=endpoint_z,
                suffix_names=np.array(sorted(templates)),suffix_cdf=np.stack([templates[a] for a in sorted(templates)]))
    trained={}
    for budget in (0,8,16):
        design=marker_design(bulk[rs,:16],budget,f,lib[rs],suffix)
        coef,intercept=fit_map(design,pop[re],weights)
        trained[budget]=(coef,intercept)
        stored[f"direct{budget}_coef"],stored[f"direct{budget}_bias"]=coef,intercept
    position={s:j for j,s in enumerate(te)}
    routes={}
    correction=[]

    def add(metric,context,keys,pred,truth,ids,halves):
        error=pred-truth
        denom=(error**2).mean(-1)
        for clone,value in zip(ids,denom):
            rows.append((held,k,metric,context,keys,str(clone),float(value)))
        # Only score split diagnostics where every participating endpoint has both disjoint halves.
        split_ok=np.isfinite(halves).all((0,2))
        for ix in np.flatnonzero(split_ok):
            h0,h1=halves[:,ix]
            cross=float(np.mean((pred[ix]-h0)*(pred[ix]-h1)))
            noise.append((held,k,metric,context,keys,str(ids[ix]),cross,
                          float(np.mean((h0-h1)**2)/4)))

    for key in sorted(t for t in f.files if t.endswith("_test") and "__" not in t):
        route=key[:-5]
        s,e=f[key].T
        if not len(s):
            continue
        if not np.isin(s,te).all() or not np.array_equal(clones[s],clones[e]) or not (lib[e]==route).all():
            raise ValueError("Mismatched physical clone/route outcome")
        dest=route.split("to")[1]
        act=np.searchsorted(levels,dest)
        np.testing.assert_allclose(bulk[e,16:],f[route+"_truth"],atol=1e-7)
        pred={}
        for budget in ("0","A","AB"):
            starts=f["cut_"+budget][[position[x] for x in s]]
            for method in ("replicated","paired","uniform","shared","endpoint"):
                name=method+"_"+budget
                archived=f[route+"_"+name+"_z"]
                # Both suffix paths must start from the same stored clone state.
                z=ct.advance(starts,act,f,method)
                np.testing.assert_allclose(z,archived,atol=1e-8)
                pred[name]=archived@reader+bias
        for budget,label in ((0,"0"),(8,"A"),(16,"AB")):
            coeff,offset=trained[budget]
            feat=marker_design(bulk[s,:16],budget,f,lib[s],np.repeat(dest,len(s)))
            pred["direct_"+label]=feat@coeff+offset
        pred["suffix_mean"]=np.broadcast_to(templates[dest],pop[e].shape)
        # Diagnostic only. The real endpoint RNA supplies more information than a cut forecast.
        pred["measured_endpoint_z"]=((bulk[e,16:]-f["center"])@f["basis"])@reader+bias
        stored[key]=f[key]
        routes[route]={int(g):j for j,g in enumerate(s)},{}
        for name,raw in pred.items():
            bound=monotone(raw)
            if np.any(np.diff(bound.reshape(-1,2,3),axis=2)<-1e-10):
                raise ValueError("CDF ordering violation")
            routes[route][1][name]=bound
            stored[route+"_"+name]=bound
            # Affine, unbounded versions distinguish nonlinear clipping effects on clone interactions.
            if name in ("replicated_AB","paired_AB","shared_AB","uniform_AB"):
                tag=name+"_affine"
                routes[route][1][tag]=raw
                stored[route+"_"+tag]=raw
            if route==held:
                correction.append((name,len(s),float(np.mean(np.abs(bound-raw)>1e-9))))
        if route==held:
            for name,pr in routes[route][1].items():
                add("endpoint",route,name,pr,pop[e],clones[s],half[:,e])
                if name.endswith("_affine"):
                    continue
                # Mean of the Bernoulli scores on individual cells at six thresholds.
                brier=np.mean((pr-pop[e])**2+pop[e]*(1-pop[e]),axis=1)
                rows.extend((held,k,"endpoint_brier",route,name,str(c),float(v)) for c,v in zip(clones[s],brier))
            coverage.append(dict(held=held,fold=k,kind="endpoint",context=route,
                                 observations=len(e),cells=int(n[e].sum()),distinct_clones=len(set(clones[s])),
                                 endpoint_cell_counts=n[e].tolist(),train_cuts=len(tr),train_endpoints=len(re),
                                 train_routes=len(set(rt)),score_genes=len(f["targets"])))

    for key in sorted(t for t in f.files if t.endswith("_test") and "__" in t):
        pair=key[:-5]
        left,right=pair.split("__")
        s,a,b=f[key].T
        if not len(s):
            continue
        if held not in (left,right) or not np.array_equal(clones[s],clones[a]) or not np.array_equal(clones[s],clones[b]):
            raise ValueError("Unmatched clone branch")
        if not ((lib[a]==left).all() and (lib[b]==right).all() and len(set(clones[s]))==len(s)):
            raise ValueError("Branch libraries or unique clone identity differ")
        lmap,lp=routes[left]
        rmap,rp=routes[right]
        ls,rs_=([mapper[int(row)] for row in s] for mapper in (lmap,rmap))
        truth=pop[a]-pop[b]
        halves=half[:,a]-half[:,b]
        stored[key]=f[key]
        contrasts={name:lp[name][ls]-rp[name][rs_] for name in lp}
        contrasts["zero"]=np.zeros_like(truth)
        tied=contrasts["shared_AB_affine"]
        np.testing.assert_allclose(tied,np.broadcast_to(tied[0],tied.shape),atol=1e-8)
        for name,pr in contrasts.items():
            stored[pair+"_"+name]=pr
            add("branch",pair,name,pr,truth,clones[s],halves)
            for i,j in combinations(range(len(s)),2):
                # Both members get the same pair loss for equal-clone macro aggregation.
                for label in (clones[s[i]],clones[s[j]]):
                    add("clone_by_branch",pair,name,(pr[i]-pr[j])[None],
                        (truth[i]-truth[j])[None],[label],(halves[:,i]-halves[:,j])[:,None,:])
        coverage.append(dict(held=held,fold=k,kind="branch",context=pair,observations=len(s),
                             clone_pairs=len(s)*(len(s)-1)//2,cells=int(n[np.r_[a,b]].sum()),
                             endpoint_cell_counts=np.column_stack((n[a],n[b])).tolist()))
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/f"fold_{k}.npz",**stored)
    return correction


def main(args):
    lib,clone,genes,n,assay=cell_data(args.cells,args.legacy)
    report=json.loads((args.run/"summary.json").read_text())
    rows,noise,coverage,corrections=[],[],[],[]
    cache={}
    for route in report["held_routes"]:
        for k in range(5):
            with np.load(args.run/route/f"fold_{k}.npz",allow_pickle=False) as f:
                key=(tuple(f["panel"]),tuple(f["train_source"]))
                if key not in cache:
                    cache[key]=assay(f["panel"],f["train_source"])
                adjustments=analyze(f,route,k,lib,clone,genes,n,cache[key],args.out/route,
                                    rows,noise,coverage)
                corrections.extend((route,k,*x) for x in adjustments)
    columns=["held","fold","metric","context","method","clone","mse"]
    frame=pd.DataFrame(rows,columns=columns)
    frame.to_csv(args.out/"unit_losses.csv",index=False)
    split=pd.DataFrame(noise,columns=columns[:-1]+["cross_half_loss","quarter_half_disagreement"])
    split.to_csv(args.out/"half_losses.csv",index=False)
    corr=pd.DataFrame(corrections,columns=["held","fold","method","endpoints","fraction_adjusted"])
    corr.to_csv(args.out/"projection.csv",index=False)
    # Match the aggregation in clone_transfer. For split products retain signed mean squared errors.
    split_summary={}
    for (metric,method),group in split.groupby(["metric","method"]):
        vals=["cross_half_loss","quarter_half_disagreement"]
        by=group.groupby(["held","context","clone"])[vals].mean().groupby(["context","clone"]).mean()
        macro=by.groupby("clone").mean().mean()
        split_summary.setdefault(metric,{})[method]=dict(**{c:float(macro[c]) for c in vals},
                                                       clones=by.index.get_level_values("clone").nunique())
    summary=dict(scores=ct.summarize(frame),split_diagnostics=split_summary,coverage=coverage,
                 distinct_readout_fits=len(cache),held_routes=report["held_routes"],folds=5,
                 assay="Two cut-only single-cell PCA axes, three weighted cut quartiles each; equal mass per "
                       "training cut population, then equal cells within a population. Single-cell expression is "
                       "log1p(10000*UMI/all-gene cell depth). These six CDF evaluations do not identify the "
                       "full joint transcriptome distribution or single-cell trajectories.",
                 models="One shared ridge CDF reader per fold on measured 7-D endpoint pseudobulk states and "
                        "training endpoint CDFs. It is identical across all gated/paired/shared forecast states. "
                        "Primary CDFs use bounded isotonic projection; *_affine are unclipped diagnostics and "
                        "can exceed probability bounds. Even a tied shared operator can yield a nonzero clone "
                        "interaction after projection. Destination mean averages training routes equally; direct0 "
                        "uses additive prefix/suffix indicators, direct A/AB add the identical 8/16 cut genes "
                        "and suffix-by-marker terms with no held-route intercept. measured_endpoint_z is a "
                        "post-hoc decoder diagnostic that reads real endpoint RNA, not a cut-time competitor.",
                 loss="Six-threshold mean squared probability error. Scores are equal-clone RMSE after averaging "
                      "repeated held scenarios per context. endpoint_brier reports square root of average "
                      "per-cell threshold Brier score with the same equal-clone weighting.",
                 noise="Within each library/clone, split distinct cells by seed-0 hashed ID, alternating "
                       "in sorted order. Signed cross-half residual products and quarter mean squared half "
                       "disagreement are reported only on complete halves. The latter approximates full-sample "
                       "sampling variance for balanced halves; halves share one parental culture. No independent "
                       "parent-library replication; six threshold events on the same cell are dependent.")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cells","run","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--legacy",type=Path,default=Path(__file__).resolve().parent.parent/"2026-12-11-clonal-rna-branch-flow")
    main(p.parse_args())
