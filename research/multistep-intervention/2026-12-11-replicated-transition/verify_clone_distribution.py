"""Independently replay the WM989 CDF readouts and compare clone-sensitivity gates on matched rows."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def equal(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-7,atol=2e-9,equal_nan=True)


def raw_cells(root):
    groups=pd.read_csv(root/"groups.tsv",sep="\t",dtype={"clone":str,"library":str})
    cells=pd.read_csv(root/"cells.tsv",sep="\t",dtype={"clone":str,"library":str,"cell_id":str})
    genes=np.array((root/"genes.txt").read_text(encoding="utf-8-sig").splitlines())
    index=pd.MultiIndex.from_frame(groups[["library","clone"]])
    membership=index.get_indexer(pd.MultiIndex.from_frame(cells[["library","clone"]]))
    if min(membership)<0 or not index.is_unique or not cells.cell_id.is_unique:
        raise ValueError("Unresolved group or cell ID")
    n=np.bincount(membership,minlength=len(groups))
    np.testing.assert_array_equal(n,groups.n)
    offsets,cols,values=[np.memmap(root/name,dtype="<i4",mode="r")
                         for name in ("indptr.i32","indices.i32","counts.i32")]
    if len(offsets)!=len(cells)+1 or offsets[0]!=0 or offsets[-1]!=len(values) or len(cols)!=len(values):
        raise ValueError("Raw CSR pointer/stream length mismatch")
    umi=csr_matrix((values,cols,offsets),shape=(len(cells),len(genes)),copy=False)
    depths=np.asarray(umi.sum(1)).ravel()
    if min(depths)<=0 or min(n)<=0:
        raise ValueError("Empty assay registration")
    half=np.zeros(len(cells),int)
    hashes=[sha256(bytes(4)+s.encode()).digest() for s in cells.cell_id]
    ordered=sorted(range(len(cells)),key=lambda i:(membership[i],hashes[i],cells.cell_id.iat[i]))
    for group_rows in np.split(np.asarray(ordered),np.cumsum(n)[:-1]):
        half[group_rows[1::2]]=1
    def counts_by_group(vals,group,num):
        return np.stack([np.bincount(group,weights=v,minlength=num) for v in vals.T],axis=1)
    def assay(f,d):
        panel=f["panel"]
        np.testing.assert_array_equal(genes[panel[16:]],d["score_gene"])
        raw=umi[:,panel].toarray().astype(float)
        cell=np.log1p(1e4*raw[:,16:]/depths[:,None])
        bulk=np.log1p(1e4*counts_by_group(raw,membership,len(n))/
                      np.bincount(membership,weights=depths)[:,None])
        tr=f["train_source"]
        incl=np.isin(membership,tr)
        weight=1./(len(tr)*n[membership[incl]])
        axes,center,bins=d["axes"],d["cell_center"],d["thresholds"]
        equal(center,np.average(cell[incl],weights=weight,axis=0))
        xc=cell[incl]-center
        cov=(xc*weight[:,None]).T@xc
        eig=np.linalg.eigvalsh(cov)[-2:]
        equal(axes@axes.T,np.eye(2))
        equal(cov@axes.T,axes.T*eig)
        loc=(cell-center)@axes.T
        for j in range(2):
            order=np.argsort(loc[incl,j],kind="stable")
            c=np.cumsum(weight[order])
            bounds=loc[incl,j][order[np.searchsorted(c,[.25*c[-1],.5*c[-1],.75*c[-1]])]]
            equal(bounds,bins[j])
        bits=(loc[:,:,None]<=bins).reshape(-1,6)
        observed=counts_by_group(bits,membership,len(n))/n[:,None]
        hh=membership+len(n)*half
        nh=np.bincount(hh,minlength=2*len(n))
        weighted=counts_by_group(bits,hh,2*len(n))
        halves=np.divide(weighted,nh[:,None],out=np.full_like(weighted,np.nan),
                         where=nh[:,None]>0).reshape(2,len(n),6)
        equal(d["empirical_cdf"],observed)
        equal(d["half_cdf"],halves)
        return bulk,observed,halves
    return groups.library.to_numpy(str),groups.clone.to_numpy(str),n,assay


def project(raw):
    """Independent isotonic regression by enumerating all four partitions of a triple."""
    arr=raw.reshape(-1,3)
    valid=np.isfinite(arr).all(1)
    x=arr[valid]
    out=np.full_like(arr,np.nan)
    if len(x):
        a,b,c=x.T
        ab=(a+b)/2
        bc=(b+c)/2
        pool=x.mean(1)
        candidates=np.stack((x,np.column_stack((ab,ab,c)),np.column_stack((a,bc,bc)),
                             np.column_stack((pool,pool,pool))))
        losses=np.square(candidates-x).sum(2)
        losses[np.any(np.diff(candidates,axis=2)<0,axis=2)]=np.inf
        out[valid]=np.clip(candidates[losses.argmin(0),np.arange(len(x))],0.,1.)
    return out.reshape(raw.shape)


def reader_for(f,d,bulk,cdf):
    end,route=f["train_end"],f["route"]
    x=(bulk[end,16:]-f["center"])@f["basis"]
    keys,rev,count=np.unique(route,return_inverse=True,return_counts=True)
    w=1./(len(keys)*count[rev])
    mx,my=w@x,w@cdf[end]
    design=(x-mx)*np.sqrt(w[:,None])
    penalty=max(.1*np.sum(design**2)/x.shape[1],1e-8)
    coef=np.linalg.lstsq(np.vstack((design,np.sqrt(penalty)*np.eye(x.shape[1]))),
                         np.vstack(((cdf[end]-my)*np.sqrt(w[:,None]),np.zeros((x.shape[1],6)))),rcond=None)[0]
    equal(x,d["training_endpoint_z"])
    equal(coef,d["reader"])
    equal(my-mx@coef,d["bias"])
    return coef,my-mx@coef


def replay(f,d,held,k,data,lib,clone,n,full,obs,used):
    bulk,cdf,halves=data
    tr,te,re,rt=(f[s] for s in ("train_source","test_source","train_end","route"))
    if np.intersect1d(tr,re).size or held in rt or set(clone[te])&set(clone[np.r_[tr,re]]) or not np.isin(lib[tr],f["levels"]).all():
        raise ValueError("Forbidden source population in training")
    np.testing.assert_array_equal(lib[re],rt)
    for old,new in (("train_source","train_cut"),("test_source","test_cut"),("train_start","train_start"),
                    ("train_end","train_end"),("route","train_route")):
        np.testing.assert_array_equal(f[old],d[new])
    read,bias=reader_for(f,d,bulk,cdf)
    prefix=np.searchsorted(f["levels"],lib[te])
    context=(f["means"][prefix,16:]-f["center"])@f["basis"][:,:2]
    panel=bulk[te,:16]-f["means"][prefix,:16]
    A=panel[:,::2]/f["scale_a"]
    da=A@f["gain_a"]
    db=(panel[:,1::2]/f["scale_b"]-A@f["predict_b"])@f["gain_b"]
    indiv=da+db
    donor=f["donor"]
    take=donor>=0
    if not np.all(lib[te[take]]==lib[te[donor[take]]]) or np.any(clone[te[take]]==clone[te[donor[take]]]):
        raise ValueError("Mismatched exchange donor")
    other,other_b=np.full_like(indiv,np.nan),np.full_like(indiv,np.nan)
    other[take]=indiv[donor[take]]
    other_b[take]=da[take]+db[donor[take]]
    equal(np.column_stack((context,indiv)),f["cut_AB"])
    equal(np.column_stack((context,other_b)),f["cut_swap_B"])
    lookup={row:i for i,row in enumerate(te)}
    route_results={}
    normscale=[]
    for key in sorted(x for x in f.files if x.endswith("_test") and "__" not in x):
        route=key[:-5]
        src,end=f[key].T
        if not len(src):
            continue
        if not (lib[end]==route).all() or not np.array_equal(clone[src],clone[end]) or not np.isin(src,te).all():
            raise ValueError("Source/terminal record mismatch")
        ix=np.array([lookup[s] for s in src])
        a=np.searchsorted(f["levels"],route.split("to")[1])
        template,g,both=f["template"][a],f["gate"][a,:,None],f["both"][a]
        if np.linalg.norm(both)>0:
            tau=np.linalg.norm(g*both)/np.linalg.norm(both)
        else:
            tau=0.
        normscale.append(dict(action=str(f["levels"][a]),gate_mean=float(g.mean()),norm_matched=float(tau)))
        controls={"replicated_AB":(g,indiv),"paired_AB":(1.,indiv),"shared_AB":(0.,indiv),
                  "uniform_AB":(g.mean(),indiv),"fixed25_AB":(.25,indiv),"norm_AB":(tau,indiv),
                  "swap_AB":(g,other),"swap_B":(g,other_b)}
        forecast={}
        for lab,(mult,feature) in controls.items():
            end_z=template[0]+context[ix]@template[1:]+feature[ix]@(f["shared"]+mult*both)
            raw=end_z@read+bias
            forecast[lab]=project(raw)
            forecast[lab+"_affine"]=raw
            if lab in ("replicated_AB","paired_AB","shared_AB","uniform_AB"):
                equal(raw,d[route+"_"+lab+"_affine"])
                equal(forecast[lab],d[route+"_"+lab])
        route_results[route]={s:i for i,s in enumerate(src)},forecast
        if route==held:
            for j,(s,e) in enumerate(zip(src,end)):
                collect(held,k,"endpoint",route,(s,),(e,),cdf[e],halves[:,e],{m:v[j] for m,v in forecast.items()},
                        clone,n,full,obs,used)
    for key in sorted(x for x in f.files if x.endswith("_test") and "__" in x):
        pair=key[:-5]
        left,right=pair.split("__")
        ss,ea,eb=f[key].T
        if not len(ss):
            continue
        if (held not in (left,right) or not np.array_equal(clone[ss],clone[ea])
                or not np.array_equal(clone[ss],clone[eb]) or len(set(clone[ss]))!=len(ss)):
            raise ValueError("Unmatched context")
        li,lp=route_results[left]
        ri,rp=route_results[right]
        il=[li[s] for s in ss]
        ir=[ri[s] for s in ss]
        pred={m:v[il]-rp[m][ir] for m,v in lp.items()}
        truth=cdf[ea]-cdf[eb]
        half=halves[:,ea]-halves[:,eb]
        pred["zero"]=np.zeros_like(truth)
        equal(pred["shared_AB_affine"],np.broadcast_to(pred["shared_AB_affine"][0],truth.shape))
        for lab in ("replicated_AB","paired_AB","shared_AB","uniform_AB"):
            equal(pred[lab],d[pair+"_"+lab])
            equal(pred[lab+"_affine"],d[pair+"_"+lab+"_affine"])
        for j,s in enumerate(ss):
            collect(held,k,"branch",pair,(s,),(ea[j],eb[j]),truth[j],half[:,j],{m:v[j] for m,v in pred.items()},
                    clone,n,full,obs,used)
        for i,j in combinations(range(len(ss)),2):
            collect(held,k,"clone_by_branch",pair,(ss[i],ss[j]),(ea[i],eb[i],ea[j],eb[j]),
                    truth[i]-truth[j],half[:,i]-half[:,j],{m:v[i]-v[j] for m,v in pred.items()},
                    clone,n,full,obs,used)
    return dict(held=held,fold=k,training_cuts=len(tr),training_endpoints=len(re),
                training_routes=len(set(rt)),held_clones=len(set(clone[te])),uniform_scalings=normscale)


def collect(held,k,metric,context,source,ends,truth,half,pred,clones,n,records,observations,used):
    cells=n[list(ends)]
    used.setdefault(metric,set()).update(ends)
    ident=(held,k,metric,context,str(clones[source[0]]),str(clones[source[1]]) if len(source)==2 else "")
    split_ok=np.isfinite(half).all()
    variance=float(np.mean((half[0]-half[1])**2)/4) if split_ok else np.nan
    reproducible=float(np.mean(half[0]*half[1])) if split_ok else np.nan
    observations.append((*ident,min(cells),max(cells),float(np.mean(truth**2)),variance,reproducible))
    for name,value in pred.items():
        if np.isfinite(value).all():
            loss=float(np.mean(np.square(value-truth)))
            half_loss=float(np.mean((value-half[0])*(value-half[1]))) if split_ok else np.nan
            records.append((*ident,name,loss,half_loss))


IDS=["held","fold","metric","context","c1","c2"]


def clone_weighted(df,columns):
    # The original risk assigns a clone-pair loss to both members, then averages
    # within held scenario/clone/context, across held scenarios, then within clone.
    a=df.assign(clone=df.c1)
    b=df[df.metric=="clone_by_branch"].assign(clone=df.c2)
    long=pd.concat((a,b),ignore_index=True)
    first=long.groupby(["held","context","clone"])[columns].mean()
    return first.groupby(["context","clone"]).mean()


def matched_table(wide,metric,own,other):
    if own not in wide or other not in wide:
        return dict(instances=0)
    df=wide[wide.metric==metric][IDS+[own,other]].dropna().copy()
    if df.empty:
        return dict(instances=0)
    df=df.rename(columns={own:"own",other:"other"})
    df["delta"]=df.other-df.own
    tbl=clone_weighted(df,["own","other","delta"])
    by_clone=tbl.groupby("clone").mean()
    def read(frame):
        vec=frame["delta"].to_numpy()
        return dict(own_rmse=float(np.sqrt(frame.own.mean())),other_rmse=float(np.sqrt(frame.other.mean())),
                    other_minus_own_mse=float(vec.mean()),wins=int(sum(vec>1e-12)),ties=int(sum(abs(vec)<=1e-12)),
                    losses=int(sum(vec< -1e-12)))
    per={str(c):read(block) for c,block in tbl.groupby("context")}
    return dict(instances=len(df),clone_contexts=len(tbl),clones=len(by_clone),
                unique_clone_or_pairs=int(df[["context","c1","c2"]].drop_duplicates().shape[0]),
                by_clone=read(by_clone),by_context=per,context_wins=int(sum(v["other_minus_own_mse"]>1e-12 for v in per.values())),
                row_wins=int((df.delta>1e-12).sum()),row_ties=int((df.delta.abs()<=1e-12).sum()),
                row_losses=int((df.delta< -1e-12).sum()))


def main(args):
    lib,clone,n,assay=raw_cells(args.cells)
    fold_id={c:i%5 for i,c in enumerate(sorted(set(clone),key=lambda c:sha256(c.encode()).digest()))}
    fold_of_group=np.array([fold_id[c] for c in clone])
    old=json.loads((args.distribution/"summary.json").read_text())
    source=json.loads((args.run/"summary.json").read_text())
    np.testing.assert_array_equal(source["held_routes"],old["held_routes"])
    obs,records,used,register=[],[],{},[]
    cache={}
    for held in old["held_routes"]:
        for k in range(5):
            with np.load(args.distribution/held/f"fold_{k}.npz",allow_pickle=False) as d, \
                 np.load(args.run/held/f"fold_{k}.npz",allow_pickle=False) as f:
                if (str(f["held"].item())!=held or int(f["fold"])!=k or
                        np.any(fold_of_group[np.r_[f["train_source"],f["train_end"]]]==k) or
                        np.any(fold_of_group[f["test_source"]]!=k)):
                    raise ValueError("Source archive disagrees with the global hashed clone holdout")
                # Include the archived numerical readout to detect altered repeated fits.
                key=(tuple(f["panel"]),tuple(f["train_source"]),d["axes"].tobytes(),
                     d["cell_center"].tobytes(),d["thresholds"].tobytes())
                if key not in cache:
                    cache[key]=assay(f,d)
                else:
                    equal(d["empirical_cdf"],cache[key][1])
                    equal(d["half_cdf"],cache[key][2])
                register.append(replay(f,d,held,k,cache[key],lib,clone,n,records,obs,used))
    frame=pd.DataFrame(records,columns=IDS+["method","mse","cross_half_mse"])
    features=pd.DataFrame(obs,columns=IDS+["min_cells","max_cells","truth_energy","quarter_half_disagreement","cross_half_truth_energy"])
    if features.duplicated(IDS).any() or frame.duplicated(IDS+["method"]).any():
        raise ValueError("Biological unit was reused within a single held scenario")
    wide=frame.pivot(index=IDS,columns="method",values="mse").reset_index()
    # Reproduce the complete original per-clone score ledger for the audited methods.
    archive=pd.read_csv(args.distribution/"unit_losses.csv",dtype={"clone":str})
    original=pd.read_csv(args.distribution/"half_losses.csv",dtype={"clone":str})
    known=["replicated_AB","shared_AB","paired_AB","uniform_AB","zero"]
    known += [m+"_affine" for m in known[:-1]]
    registered=frame[frame.method.isin(known)]
    long=pd.concat((registered.assign(clone=registered.c1),
                    registered[registered.metric=="clone_by_branch"].assign(clone=registered.c2)),ignore_index=True)
    keys=["held","fold","metric","context","method","clone"]
    archive=archive[archive.method.isin(known)&archive.metric.isin(features.metric.unique())]
    left=archive.sort_values(keys+["mse"])
    right=long.sort_values(keys+["mse"])
    np.testing.assert_array_equal(left[keys].to_numpy(),right[keys].to_numpy())
    equal(left.mse,right.mse)
    original=original[original.method.isin(known)&original.metric.isin(features.metric.unique())].sort_values(keys+["cross_half_loss"])
    rebuilt=long.dropna(subset=["cross_half_mse"]).sort_values(keys+["cross_half_mse"])
    np.testing.assert_array_equal(original[keys].to_numpy(),rebuilt[keys].to_numpy())
    equal(original.cross_half_loss,rebuilt.cross_half_mse)
    matched,sparsity={},{}
    for metric,part in features.groupby("metric"):
        candidates=("zero","shared_AB","uniform_AB","fixed25_AB","norm_AB","paired_AB","swap_AB","swap_B")
        matched[metric]={}
        for suffix in ("","_affine"):
            own="replicated_AB"+suffix
            for c in candidates:
                other=c if c=="zero" else c+suffix
                matched[metric][own+"_vs_"+other]=matched_table(wide,metric,own,other)
            if suffix:
                matched[metric]["bounded_vs_own_affine"]=matched_table(wide,metric,"replicated_AB",own)
        ep=np.array(sorted(used[metric]))
        complete=part.dropna(subset=["quarter_half_disagreement"])
        noise_fields=["quarter_half_disagreement","truth_energy","cross_half_truth_energy"]
        half_stats=(clone_weighted(complete,noise_fields).groupby("clone").mean().mean().to_dict()
                    if len(complete) else {})
        sparsity[metric]=dict(scenario_instances=len(part),unique_measured_groups=len(ep),
                             groups_one_cell=int((n[ep]==1).sum()),groups_two_cells=int((n[ep]==2).sum()),
                             groups_up_to_four_cells=int((n[ep]<=4).sum()),median_cells=float(np.median(n[ep])),
                             rows_with_one_cell_component=int((part.min_cells==1).sum()),
                             rows_with_up_to_two_cell_component=int((part.min_cells<=2).sum()),
                             complete_split_instances=len(complete),split_only_clone_macro=half_stats)
        for name in known:
            xx=registered[(registered.metric==metric)&(registered.method==name)]
            if len(xx):
                averaged=clone_weighted(xx,["mse"])
                rmse=np.sqrt(averaged.groupby("clone").mean().mse.mean())
                equal(old["scores"][metric][name]["clone_rmse"],rmse)
    frame.to_csv(args.distribution/"verified_pair_losses.csv",index=False)
    features.to_csv(args.distribution/"verified_cell_support.csv",index=False)
    result=dict(passed=True,registered_folds=len(register),raw_readouts=len(cache),original_loss_rows=len(left),
                original_half_rows=len(original),coverage=sparsity,matched=matched,train_register=register,
                meaning="All comparisons use identical eligible raw endpoints and held-route/clone scenarios. "
                        "Positive other-minus-own MSE favors the gate. Clone-level counts average over scenarios "
                        "and contexts first. Row counts may repeat a biological pair in opposite held-route "
                        "scenarios. swap_AB exchanges both marker contributions at fixed own prefix; swap_B "
                        "retains own A and exchanges the incremental B contribution. Both exchange partners "
                        "are held clones at the same prefix. norm_AB matches the training gated operator's "
                        "Frobenius norm per action; fixed25_AB takes one quarter of the unrestricted paired "
                        "operator. Uniform_AB uses the original training mean row gate. Affine controls are "
                        "unbounded diagnostics, not probabilities. Six empirical CDF points are dependent and "
                        "the hashed disjoint-cell halves come from the same library, not replicate cultures.")
    (args.distribution/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cells","run","distribution"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
