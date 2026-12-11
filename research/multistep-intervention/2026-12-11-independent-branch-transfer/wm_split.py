"""WM989: symmetric independent cut-cell halves and reliability of clone-state updates."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def cells(path):
    group=pd.read_csv(path/"groups.tsv",sep="\t",dtype={"library":str,"clone":str})
    cell=pd.read_csv(path/"cells.tsv",sep="\t",dtype={"library":str,"clone":str,"cell_id":str})
    gene=np.array((path/"genes.txt").read_text(encoding="utf-8-sig").splitlines())
    gid=pd.MultiIndex.from_frame(group[["library","clone"]]).get_indexer(pd.MultiIndex.from_frame(cell[["library","clone"]]))
    if min(gid)<0 or not cell.cell_id.is_unique:
        raise ValueError("Invalid cell register")
    n=np.bincount(gid,minlength=len(group))
    np.testing.assert_array_equal(n,group.n)
    depth_index,indices,values=[np.memmap(path/f,dtype="<i4",mode="r") for f in ("indptr.i32","indices.i32","counts.i32")]
    if len(depth_index)!=len(cell)+1 or depth_index[-1]!=len(indices) or len(values)!=len(indices):
        raise ValueError("Cell count matrix does not match source register")
    mat=csr_matrix((values,indices,depth_index),shape=(len(gid),len(gene)),copy=False)
    depth=np.asarray(mat.sum(1)).ravel()
    if min(depth)<=0:
        raise ValueError("Zero-depth cell")
    digests=[sha256(bytes(4)+s.encode()).digest() for s in cell.cell_id]
    order=np.array(sorted(range(len(gid)),key=lambda i:(gid[i],digests[i],cell.cell_id.iat[i])))
    members=np.split(order,np.cumsum(n)[:-1])
    def marker_accessor(cols):
        small=mat[:,cols].toarray().astype(float)
        cache={}
        def measure(rows,ks):
            ans=np.full((len(rows),2,len(cols)),np.nan)
            for i,(row,k) in enumerate(zip(rows,ks)):
                if k<1:
                    continue
                if k>n[row]//2:
                    raise ValueError("Split requests more cells than observed")
                if (row,k) not in cache:
                    cut=members[row][:2*k]
                    cache[row,k]=np.stack([np.log1p(1e4*small[cut[h::2]].sum(0)/depth[cut[h::2]].sum())
                                           for h in (0,1)])
                ans[i]=cache[row,k]
            return ans
        return measure
    return group.library.to_numpy(str),group.clone.to_numpy(str),gene,n,order,marker_accessor


def split_updates(f,raw,lib):
    prefix=np.searchsorted(f["levels"],lib)
    residual=raw-f["means"][prefix,None,:16]
    aa=residual[:,:,::2]/f["scale_a"]
    bb=residual[:,:,1::2]/f["scale_b"]
    return np.stack((aa@f["gain_a"],(bb-aa@f["predict_b"])@f["gain_b"]),axis=2)


def reliability(parts,ks,prefix):
    # Equal mass per eligible prefix and per clone within it. Each prefix has one row per clone.
    # Include A+B as a third diagnostic for the uniform shrinkage comparator.
    blocks=np.concatenate((parts,parts.sum(axis=2,keepdims=True)),axis=2)
    vis,noise,mean_noise=[],[],[]
    for h in np.unique(prefix):
        keep=(prefix==h)&(ks>0)
        if keep.sum()<2:
            continue
        z=blocks[keep]
        centered=z-z.mean(0)
        vis.append((centered[:,0]*centered[:,1]).mean((0,2))*len(z)/(len(z)-1))
        disagreement=np.square((z[:,0]-z[:,1])/2).mean(2)
        noise.append(np.mean(ks[keep,None]*disagreement,axis=0))
        mean_noise.append(disagreement.mean(0))
    if not vis:
        raise ValueError("No training prefix has two split-observed cut clones")
    signed=np.mean(vis,axis=0)
    signal=np.maximum(signed,0.)
    noise=np.mean(noise,axis=0)
    avg=np.mean(mean_noise,axis=0)
    uniform=signal[2]/max(signal[2]+avg[2],1e-20)
    return signed,signal,noise,avg,uniform,len(vis)


def shrink(parts,k,signal,noise,uniform):
    d=parts.mean(axis=1)
    variance=np.square((parts[:,0]-parts[:,1])/2).mean(axis=-1)
    expected=noise[None,:2]/np.maximum(k[:,None],1)
    def gain(v):
        return signal[:2]/np.maximum(signal[:2]+v,1e-20)
    by_count=gain(expected)
    local=gain((expected+variance)/2)
    updates={"zero":np.zeros_like(d[:,0]),"only_A":d[:,0],"only_B":d[:,1],
             "unshrunk":d.sum(1),"uniform":uniform*d.sum(1),"count":(by_count[:,:,None]*d).sum(1),
             "local":(local[:,:,None]*d).sum(1)}
    return updates,by_count,local


def isotonic(x):
    z=x.reshape(-1,2,3)
    out=np.empty_like(z)
    for k in range(3):
        out[:,:,k]=np.maximum.reduce([np.minimum.reduce([z[:,:,i:j+1].mean(2) for j in range(k,3)])
                                     for i in range(k+1)])
    return np.clip(out.reshape(x.shape),0.,1.)


def advance(f,d,context,updates,action,law):
    base=f["template"][action]
    g=f["gate"][action,:,None]
    scale=g.mean() if law=="scalar" else g
    mat=f["shared"]+scale*f["both"][action]
    end=base[0]+context@base[1:]+updates@mat
    return end@d["reader"]+d["bias"]


def features(f,half,k,first,last,budget):
    p=np.searchsorted(f["levels"],first)
    a=np.searchsorted(f["levels"],last)
    one=np.eye(len(f["levels"]))
    cols=np.arange(16) if budget==16 else np.arange(0,16,2)
    # Same two cell aliquots as the state model; symmetric under interchange of halves.
    level=(half.mean(1)-f["means"][p,:16])[:,cols]
    disagreement=np.abs(half[:,0]-half[:,1])[:,cols]/2
    src=np.column_stack((level,disagreement,np.log1p(k)))
    return np.column_stack((one[p],one[a],src,(src[:,:,None]*one[a,None,:]).reshape(len(k),-1)))


def ridge(x,y,route):
    keys,inv,n=np.unique(route,return_inverse=True,return_counts=True)
    w=1./(len(keys)*n[inv])
    mx,my=w@x,w@y
    sd=np.sqrt(w@((x-mx)**2))
    sd[sd<1e-8]=1.
    z=(x-mx)/sd
    g=z.T@(w[:,None]*z)
    coef=np.linalg.solve(g+max(.1*np.trace(g)/len(g),1e-8)*np.eye(len(g)),z.T@(w[:,None]*(y-my)))
    return mx,sd,my,coef


def run_fold(f,d,held,fold,lib,clone,n,measure,out,records):
    tr,te,re,rs=(f[k] for k in ("train_source","test_source","train_end","train_start"))
    if set(clone[te])&set(clone[np.r_[tr,re]]) or held in lib[re]:
        raise ValueError("Forbidden clone or route in training")
    np.testing.assert_array_equal(tr,d["train_cut"])
    np.testing.assert_array_equal(te,d["test_cut"])
    np.testing.assert_array_equal(re,d["train_end"])
    np.testing.assert_array_equal(rs,d["train_start"])
    np.testing.assert_array_equal(f["panel"],d["panel"])
    np.testing.assert_array_equal(d["counts"],n)
    kt,kv=n[tr]//2,n[te]//2
    train_half,test_half=measure(tr,kt),measure(te,kv)
    train_up=split_updates(f,train_half,lib[tr])
    test_up=split_updates(f,test_half,lib[te])
    signed,sig,noise,avg,gamma,pfx=reliability(train_up,kt,lib[tr])
    updates,alpha,local=shrink(test_up,kv,sig,noise,gamma)
    # Explicitly verify the symmetric update for the same measured marker budget.
    for name,val in shrink(test_up[:,::-1],kv,sig,noise,gamma)[0].items():
        np.testing.assert_allclose(val,updates[name],equal_nan=True)
    prefix=np.searchsorted(f["levels"],lib[te])
    context=(f["means"][prefix,16:]-f["center"])@f["basis"][:,:2]
    np.testing.assert_allclose(context,f["cut_0"][:,:2])
    pos={g:i for i,g in enumerate(te)}
    train_pos={g:i for i,g in enumerate(tr)}
    ix=np.array([train_pos[g] for g in rs])
    eligible=kt[ix]>0
    if not eligible.any():
        raise ValueError("No training edges with two cut aliquots")
    rt=f["route"][eligible]
    acts=np.array([r.split("to")[1] for r in rt])
    truth=d["empirical_cdf"]
    models={}
    saved=dict(train_source=tr,test_source=te,train_end=re,train_start=rs,train_halves=train_half,
               test_halves=test_half,train_K=kt,test_K=kv,train_delta=train_up,test_delta=test_up,
               signed_signal=signed,signal=sig,noise_times_K=noise,mean_noise=avg,uniform=gamma,
               count_gain=alpha,local_gain=local,context=context,donor=f["donor"],prefix=lib[te],clone=clone[te],
               panel=f["panel"],scores=f["targets"],eligible_direct_training_edges=eligible)
    for budget in (8,16):
        xx=features(f,train_half[ix[eligible]],kt[ix[eligible]],lib[rs[eligible]],acts,budget)
        models[budget]=ridge(xx,truth[re[eligible]],rt)
        for key,value in zip(("mean","sd","bias","coef"),models[budget]):
            saved[f"direct{budget}_{key}"]=value

    # Pair-matched own and exchanged predictions: both source clones contribute EXACTLY 2*km cells.
    # The matched-own version is separate from the all-eligible primary result.
    donor=f["donor"]
    ok=donor>=0
    if np.any(lib[te[donor[ok]]]!=lib[te[ok]]) or np.any(clone[te[donor[ok]]]==clone[te[ok]]):
        raise ValueError("Exchange donor is not a different held clone on the same first drug")
    safe=np.maximum(donor,0)
    km=np.where(ok,np.minimum(kv,kv[safe]),0)
    own_match=split_updates(f,measure(te,km),lib[te])
    other_match=split_updates(f,measure(te[safe],km),lib[te[safe]])
    own_count=shrink(own_match,km,sig,noise,gamma)
    other_count=shrink(other_match,km,sig,noise,gamma)
    saved["matched_K"]=km
    for label,idx_gain in (("count",1),("local",2)):
        left=own_match.mean(1)*own_count[idx_gain][:,:,None]
        right=other_match.mean(1)*other_count[idx_gain][:,:,None]
        updates[label+"_matched_own"]=left.sum(1)
        updates[label+"_swap_B"]=left[:,0]+right[:,1]
        updates[label+"_swap_AB"]=right.sum(1)
    for name,increment in updates.items():
        saved["cut_"+name]=np.column_stack((context,increment))
    routes={}
    def score(metric,ctx,i,m,p,y,labels,howmany):
        if not np.isfinite(p).all():
            return
        loss=float(np.mean((p-y)**2))
        for lab in labels:
            records.append((held,fold,metric,ctx,i,m,lab,howmany,loss))
    for key in sorted(x for x in f.files if x.endswith("_test") and "__" not in x):
        route=key[:-5]
        s,e=f[key].T
        if not len(s):
            continue
        if not np.array_equal(clone[s],clone[e]) or not (lib[e]==route).all():
            raise ValueError("Strict edge identity mismatch")
        signed_ix=np.array([pos[g] for g in s])
        last=route.split("to")[1]
        a=np.searchsorted(f["levels"],last)
        pred={}
        for law in ("scalar","gated"):
            for label,inc in updates.items():
                name=law+"_"+label
                raw=advance(f,d,context[signed_ix],inc[signed_ix],a,law)
                pred[name]=isotonic(raw)
                if law=="scalar" and label in ("unshrunk","count","uniform","local","zero"):
                    pred[name+"_affine"]=raw
        for budget,(mx,sd,my,coef) in models.items():
            xh=features(f,test_half[signed_ix],kv[signed_ix],lib[s],np.repeat(last,len(s)),budget)
            pred["direct"+str(budget)]=isotonic(my+((xh-mx)/sd)@coef)
        routes[route]=({g:i for i,g in enumerate(s)},pred)
        saved[key]=f[key]
        for method,values in pred.items():
            saved[route+"_"+method]=values
            if route!=held:
                continue
            for j,(g,end) in enumerate(zip(s,e)):
                cap=km[pos[g]] if ("matched" in method or "swap" in method) else kv[pos[g]]
                if cap>0:
                    score("endpoint",route,str(g),method,values[j],truth[end],[clone[g]],int(cap))
    for key in sorted(x for x in f.files if x.endswith("_test") and "__" in x):
        pair=key[:-5]
        left,right=pair.split("__")
        src,ea,eb=f[key].T
        if not len(src):
            continue
        if held not in (left,right) or not np.array_equal(clone[src],clone[ea]) or not np.array_equal(clone[src],clone[eb]):
            raise ValueError("Branch target join differs from source clone")
        li,lp=routes[left]
        ri,rp=routes[right]
        l=[li[g] for g in src]
        r=[ri[g] for g in src]
        ybranch=truth[ea]-truth[eb]
        saved[key]=f[key]
        saved[pair+"_truth"]=ybranch
        for method in lp:
            pred=lp[method][l]-rp[method][r]
            if method=="scalar_zero":
                np.testing.assert_allclose(pred,np.broadcast_to(pred[0],pred.shape),atol=1e-9)
            saved[pair+"_"+method]=pred
            cap=(km if ("matched" in method or "swap" in method) else kv)[[pos[g] for g in src]]
            for j,g in enumerate(src):
                if cap[j]>0:
                    score("branch",pair,str(g),method,pred[j],ybranch[j],[clone[g]],int(cap[j]))
            for i,j in combinations(np.flatnonzero(cap>0),2):
                score("clone_by_branch",pair,f"{src[i]}+{src[j]}",method,pred[i]-pred[j],ybranch[i]-ybranch[j],
                      clone[src[[i,j]]],int(min(cap[i],cap[j])))
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/f"fold_{fold}.npz",**saved)
    repeat=None
    if any(np.sum((lib[te]==p)&(kv>0))>=2 for p in np.unique(lib[te])):
        signed_test,_,n_test,q_test,_,pc=reliability(test_up,kv,lib[te])
        repeat=dict(prefixes=pc,cross_half_clone_energy=signed_test.tolist(),
                    mean_half_disagreement_squared=q_test.tolist(),noise_times_K=n_test.tolist())
    return dict(held=held,fold=fold,training_prefixes=pfx,signed_signal=signed.tolist(),
                sampling_noise_times_K=noise.tolist(),uniform=float(gamma),training_cuts=int(sum(kt>0)),
                held_cuts=int(sum(kv>0)),unsplittable_cut=int(sum(kv==0)),matched_donor_cuts=int(sum(km>0)),
                held_repeatability_diagnostic=repeat,
                mean_count_gain=alpha[kv>0].mean(0).tolist() if np.any(kv>0) else None,
                mean_local_gain=local[kv>0].mean(0).tolist() if np.any(kv>0) else None)


def weighted(df,cols):
    x=df.groupby(["held","context","clone"])[cols].mean()
    return x.groupby(["context","clone"]).mean()


def compare(frame,metric,own,other):
    cols=["held","fold","metric","context","instance","clone","K"]
    left=frame[(frame.method==own)&(frame.metric==metric)][cols+["mse"]].rename(columns={"mse":"own"})
    right=frame[(frame.method==other)&(frame.metric==metric)][cols+["mse"]].rename(columns={"mse":"other"})
    joined=left.merge(right,on=cols,validate="one_to_one")
    if len(joined)!=len(left) or len(joined)!=len(right):
        raise ValueError(f"Incomparable cut-cell budgets: {metric} {own} {other}")
    if joined.empty:
        return dict(instances=0)
    joined["difference"]=joined.other-joined.own
    groups=weighted(joined,["own","other","difference"])
    per=groups.groupby("clone").mean()
    return dict(instances=int(joined[cols[:5]].drop_duplicates().shape[0]),clones=len(per),
                own_rmse=float(np.sqrt(per.own.mean())),other_rmse=float(np.sqrt(per.other.mean())),
                other_minus_own_mse=float(per.difference.mean()),clone_wins=int((per.difference>1e-12).sum()),
                clone_losses=int((per.difference< -1e-12).sum()),
                by_context={str(k):float(x.difference.mean()) for k,x in groups.groupby("context")})


def main(args):
    source=json.loads((args.run/"summary.json").read_text())
    previous=json.loads((args.distribution/"summary.json").read_text())
    np.testing.assert_array_equal(source["held_routes"],previous["held_routes"])
    lib,clone,gene,n,order,access=cells(args.cells)
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/"cut_split_register.npz",cell_row_order=order,group_sizes=n,
                        library=lib,clone=clone,all_genes=gene)
    group_order={c:i%5 for i,c in enumerate(sorted(set(clone),key=lambda c:sha256(c.encode()).digest()))}
    block=np.array([group_order[c] for c in clone])
    cache,folds,records={},[],[]
    for held in source["held_routes"]:
        for k in range(5):
            with np.load(args.run/held/f"fold_{k}.npz",allow_pickle=False) as f, \
                 np.load(args.distribution/held/f"fold_{k}.npz",allow_pickle=False) as d:
                if np.any(block[f["test_source"]]!=k) or np.any(block[np.r_[f["train_source"],f["train_end"]]]==k):
                    raise ValueError("The clone register is inconsistent with the outer fold")
                np.testing.assert_array_equal(gene[f["panel"][16:]],d["score_gene"])
                if str(f["held"].item())!=held:
                    raise ValueError("Forbidden route register mismatch")
                key=tuple(f["panel"][:16])
                if key not in cache:
                    cache[key]=access(f["panel"][:16])
                folds.append(run_fold(f,d,held,k,lib,clone,n,cache[key],args.out/held,records))
    cols=["held","fold","metric","context","instance","method","clone","K","mse"]
    df=pd.DataFrame(records,columns=cols)
    df.to_csv(args.out/"unit_losses.csv",index=False)
    scores,matched={},{}
    for (metric,method),part in df.groupby(["metric","method"]):
        g=weighted(part,["mse"])
        scores.setdefault(metric,{})[method]=dict(clone_rmse=float(np.sqrt(g.groupby("clone").mean().mse.mean())),
                                                 clones=int(g.index.get_level_values("clone").nunique()),
                                                 contexts=int(g.index.get_level_values("context").nunique()))
    for metric in ("endpoint","branch","clone_by_branch"):
        out={}
        for law in ("scalar","gated"):
            for strategy in ("count","local"):
                own=law+"_"+strategy
                for other in ("unshrunk","uniform","zero","only_A","only_B","direct8","direct16"):
                    ref=other if other.startswith("direct") else law+"_"+other
                    out[own+"_vs_"+ref]=compare(df,metric,own,ref)
                for other in ("swap_AB","swap_B"):
                    out[own+"_matched_vs_"+other]=compare(df,metric,own+"_matched_own",own+"_"+other)
            out[law+"_unshrunk_vs_only_A"]=compare(df,metric,law+"_unshrunk",law+"_only_A")
        out["scalar_count_vs_local"]=compare(df,metric,"scalar_count","scalar_local")
        matched[metric]=out
    summary=dict(scores=scores,matched=matched,folds=folds,distinct_marker_panels=len(cache),
                 primary="Equal-clone clone-by-branch RMSE of scalar_count versus scalar_unshrunk and scalar_uniform; "
                         "the same frozen uniform-per-action parent transfer and CDF decoder. Positive paired error "
                         "difference favors the first method. gated is the parent coordinate-specific transfer.",
                 design="Within each library/clone, order cells by SHA256(four zero bytes + UTF8 cell ID), retain "
                        "the first 2K, K=floor(N/2), assign alternating cells to halves. Half pseudobulks use all-gene "
                        "UMI depth. Marker-to-state gains and training prefix references are frozen; the mean of the "
                        "two nonlinear half estimates need not equal a single pooled pseudobulk projection. All "
                        "comparators use the same available cut cells. Direct8 and A-only ignore block B.",
                 reliability="Raw block signal is equal-prefix sample cross-covariance of the disjoint-half updates "
                             "after within-prefix centering, averaged over the five state coordinates. Signal is clipped "
                             "at zero after pooling. Nu averages K times (half1-half2)^2/4. Count gain is S/(S+nu/K); "
                             "local gain replaces nu/K with the mean of nu/K and own observed disagreement. Uniform "
                             "uses one signal-to-total ratio estimated on training A+B increments; no future labels "
                             "entered these gains. A, B, A+B order. The 1/K noise law is an approximation for log "
                             "pseudobulks with unequal library depths; disjoint cells are not independent cultures.",
                 restriction="No empirical risk is assigned to missing half-aliquots. Only the direct baseline is "
                             "refit on split-observed training start/end edges; parent operators and CDF calibration "
                             "were frozen using all eligible original training populations. Whole apparent differences "
                             "within a split may include true clonal heterogeneity as well as sampling variation. "
                             "Matched own and donor exchanges are recomputed at min(K_own,K_donor) per clone; matched "
                             "own is the comparator for swaps. This is the same WM989 cohort, not independent validation.")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("cells","run","distribution","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    main(parser.parse_args())
