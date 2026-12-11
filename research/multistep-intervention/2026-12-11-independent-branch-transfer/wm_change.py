"""WM989: change in six registered single-cell CDF readouts from observed cut to endpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

import wm_split as wm


def cut_features(f,half,k,lib,budget):
    prefixes=np.searchsorted(f["levels"],lib)
    cols=np.arange(0,16,2) if budget==8 else np.arange(16)
    means=(half.mean(1)-f["means"][prefixes,:16])[:,cols]
    noise=np.abs(half[:,0]-half[:,1])[:,cols]/2
    return np.column_stack((np.eye(len(f["levels"]))[prefixes],means,noise,np.log1p(k)))


def linear(x,params):
    mx,sd,my,coef=params
    return wm.isotonic(my+((x-mx)/sd)@coef)


def source(cells):
    lib,clone,gene,n,order,_=wm.cells(cells)
    ptr,cols,data=[np.memmap(cells/name,dtype="<i4",mode="r") for name in ("indptr.i32","indices.i32","counts.i32")]
    raw=csr_matrix((data,cols,ptr),shape=(len(order),len(gene)),copy=False)
    depth=np.asarray(raw.sum(1)).ravel()
    members=np.split(order,np.cumsum(n)[:-1])
    return lib,clone,gene,n,order,raw,depth,members


def partitions(groups,members,rotation):
    inputs,scoring=[],[]
    for g in groups:
        ids=members[g]
        if rotation<0:
            k=len(ids)//2
            # Exact historical full-budget split, scored against all cells in the same group.
            ab=(ids[:2*k:2],ids[1:2*k:2])
            target=ids
        else:
            k=len(ids)//3
            thirds=[ids[j:3*k:3] for j in range(3)]
            target=thirds[rotation]
            ab=(thirds[(rotation+1)%3],thirds[(rotation+2)%3])
            if np.intersect1d(np.concatenate(ab),target).size or len(np.unique(np.concatenate((*ab,target))))!=3*k:
                raise ValueError("Cut evaluation and marker cell IDs overlap")
        inputs.append(ab); scoring.append(target)
    return inputs,scoring,np.array([len(a) for a,_ in inputs])


def marker_halves(inputs,counts16,depth):
    out=np.full((len(inputs),2,16),np.nan)
    for j,pair in enumerate(inputs):
        for side,ids in enumerate(pair):
            if len(ids):
                out[j,side]=np.log1p(1e4*counts16[ids].sum(0)/depth[ids].sum())
    return out


def empirical(indices,bits):
    cut=np.full((len(indices),6),np.nan)
    for j,ids in enumerate(indices):
        if len(ids):
            cut[j]=bits[ids].mean(0)
    return cut


def cut_heads(f,d,split,raw64,depth,members,lib):
    # No observed cut CDF labels are used. Training targets are readouts of the
    # fixed model's true pseudobulk cut coordinates, themselves training-side RNA.
    tr=split["train_source"]
    k=split["train_K"]
    keep=k>0
    tr=tr[keep]
    dense=np.stack([np.log1p(1e4*raw64[members[g]].sum(0)/depth[members[g]].sum()) for g in tr])
    prefix=np.searchsorted(f["levels"],lib[tr])
    ref=f["means"][prefix,16:]
    current=np.column_stack(((ref-f["center"])@f["basis"][:,:2],(dense-ref)@f["basis"][:,2:]))
    labels=wm.isotonic(d["bias"]+current@d["reader"])
    result={}
    for budget in (8,16):
        design=cut_features(f,split["train_halves"][keep],k[keep],lib[tr],budget)
        result[budget]=wm.ridge(design,labels,lib[tr])
    return result


def run_fold(f,d,split,held,k,lib,clone,gene,n,raw,depth,members,out,rows,coverage):
    te=f["test_source"]
    tr=f["train_source"]
    np.testing.assert_array_equal(tr,split["train_source"])
    np.testing.assert_array_equal(te,split["test_source"])
    np.testing.assert_array_equal(tr,d["train_cut"])
    np.testing.assert_array_equal(te,d["test_cut"])
    np.testing.assert_array_equal(f["train_end"],d["train_end"])
    if held in lib[f["train_end"]] or set(clone[te])&set(clone[np.r_[tr,f["train_end"]]]):
        raise ValueError("Forbidden route or clone in fitting support")
    panel=f["panel"]
    np.testing.assert_array_equal(panel,d["panel"])
    np.testing.assert_array_equal(panel,split["panel"])
    np.testing.assert_array_equal(gene[panel[16:]],d["score_gene"])
    np.testing.assert_array_equal(n,d["counts"])
    edges=f[held+"_test"]
    if not len(edges):
        coverage.extend(dict(held=held,fold=k,scheme=name,candidate=0,eligible=0,cut_cell_counts=[],
                             observation_cells=[],scoring_cells=[]) for name in ("full_overlap","disjoint"))
        return
    s,e=edges.T
    position={g:i for i,g in enumerate(te)}
    ix=np.array([position[g] for g in s])
    np.testing.assert_array_equal(clone[s],clone[e])
    if not (lib[e]==held).all():
        raise ValueError("Unmatched held endpoint")
    act=np.searchsorted(f["levels"],held.split("to")[1])
    dest=np.repeat(held.split("to")[1],len(s))
    counts=raw[:,panel].toarray().astype(float)
    marker,raw64=counts[:,:16],counts[:,16:]
    expr64=np.log1p(1e4*raw64/depth[:,None])
    heads=cut_heads(f,d,split,raw64,depth,members,lib)
    saved=dict(edges=edges,train_cut=tr,train_end=f["train_end"],clone=clone[s],panel=panel,
               axes=d["axes"],thresholds=d["thresholds"],cell_center=d["cell_center"],reader=d["reader"],bias=d["bias"])
    for budget,params in heads.items():
        for name,value in zip(("mean","sd","bias","coef"),params):
            saved[f"cut_direct{budget}_"+name]=value
    bits=None
    for rotation in (-1,0,1,2):
        assay="full_overlap" if rotation<0 else "disjoint"
        inp,score_cells,K=partitions(s,members,rotation)
        observations=marker_halves(inp,marker,depth)
        if rotation<0:
            np.testing.assert_allclose(observations,split["test_halves"][ix],equal_nan=True)
        delta=wm.split_updates(f,observations,lib[s])
        changes,_,_=wm.shrink(delta,K,split["signal"],split["noise_times_K"],float(split["uniform"]))
        context=split["context"][ix]
        forecast={}
        for law in ("scalar","gated"):
            for method in ("zero","only_A","unshrunk","uniform","count","local"):
                tag=law+"_"+method
                z=np.column_stack((context,changes[method]))
                predicted_cut=wm.isotonic(d["bias"]+z@d["reader"])
                predicted_end=wm.isotonic(wm.advance(f,d,context,changes[method],act,law))
                if rotation<0:
                    np.testing.assert_allclose(predicted_end,split[held+"_"+tag],equal_nan=True,atol=1e-9)
                    np.testing.assert_allclose(z,split["cut_"+method][ix],equal_nan=True,atol=1e-9)
                forecast[tag]=(predicted_cut,predicted_end)
        for budget in (8,16):
            ex=wm.features(f,observations,K,lib[s],dest,budget)
            late=linear(ex,[split[f"direct{budget}_"+key] for key in ("mean","sd","bias","coef")])
            if rotation<0:
                np.testing.assert_allclose(late,split[held+f"_direct{budget}"],equal_nan=True,atol=1e-9)
            early=linear(cut_features(f,observations,K,lib[s],budget),heads[budget])
            forecast[f"direct{budget}"]=(early,late)
            key="scalar_only_A" if budget==8 else "scalar_count"
            forecast[f"direct{budget}_common_cut"]=(forecast[key][0],late)
        prior=forecast["scalar_zero"][0]
        forecast["persist_prior"]=(prior,prior)
        own=forecast["scalar_count"][0]
        forecast["persist_count"]=(own,own)
        # Open the held cut scoring genes and held endpoint readouts only after fixing forecasts.
        if bits is None:
            pc_scores=(expr64-d["cell_center"])@d["axes"].T
            bits=(pc_scores[:,:,None]<=d["thresholds"][None]).reshape(len(expr64),6)
        real_cut=empirical(score_cells,bits)
        real_end=d["empirical_cdf"][e]
        if rotation<0:
            np.testing.assert_allclose(real_cut,d["empirical_cdf"][s])
            np.testing.assert_allclose(empirical([members[g] for g in e],bits),real_end)
        observed_change=real_end-real_cut
        key=f"r{rotation+1}_"
        saved.update({key+"K":K,key+"real_cut":real_cut,key+"real_end":real_end,
                      key+"real_change":observed_change,key+"measurements":observations})
        valid=K>0
        if rotation<=0:
            coverage.append(dict(held=held,fold=k,scheme=assay,candidate=len(s),eligible=int(sum(valid)),
                                 cut_cell_counts=n[s].tolist(),observation_cells=(2*K).tolist(),
                                 scoring_cells=[len(ids) for ids in score_cells]))
        for model,(pc,pe) in forecast.items():
            saved[key+model+"_cut"]=pc
            saved[key+model+"_end"]=pe
            err_c=pc-real_cut
            err_e=pe-real_end
            cut_mse=np.mean(err_c**2,axis=1)
            end_mse=np.mean(err_e**2,axis=1)
            cross=np.mean(err_e*err_c,axis=1)
            diff=np.mean(((pe-pc)-observed_change)**2,axis=1)
            if not np.isfinite(diff[valid]).all():
                raise ValueError("Nonfinite forecast on an eligible held row")
            np.testing.assert_allclose(diff[valid],(cut_mse+end_mse-2*cross)[valid],atol=1e-12)
            for j in np.flatnonzero(valid):
                rows.append((assay,held,k,rotation,int(s[j]),int(e[j]),clone[s[j]],model,int(K[j]),
                             len(score_cells[j]),float(cut_mse[j]),float(end_mse[j]),float(cross[j]),float(diff[j])))
    folder=out/held
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/f"fold_{k}.npz",**saved)


def main(args):
    if args.out.resolve() in (args.split.resolve(),args.distribution.resolve(),args.run.resolve()):
        raise ValueError("Output must be separate from the frozen run directories")
    lib,clone,gene,n,order,raw,depth,members=source(args.cells)
    parent=json.loads((args.run/"summary.json").read_text())
    with np.load(args.split/"cut_split_register.npz",allow_pickle=False) as registry:
        for name,value in (("cell_row_order",order),("group_sizes",n),("library",lib),("clone",clone),("all_genes",gene)):
            np.testing.assert_array_equal(registry[name],value)
    rows,coverage=[],[]
    args.out.mkdir(parents=True,exist_ok=True)
    for held in parent["held_routes"]:
        for k in range(5):
            fn=f"fold_{k}.npz"
            with np.load(args.run/held/fn,allow_pickle=False) as f, \
                 np.load(args.distribution/held/fn,allow_pickle=False) as d, \
                 np.load(args.split/held/fn,allow_pickle=False) as split:
                if str(f["held"].item())!=held or int(f["fold"])!=k:
                    raise ValueError("Archive does not match assigned holding set")
                run_fold(f,d,split,held,k,lib,clone,gene,n,raw,depth,members,args.out,rows,coverage)
    names=["scheme","held","fold","rotation","cut_group","end_group","clone","method","K","score_cells",
           "cut_mse","end_mse","error_cross_product","change_mse"]
    frame=pd.DataFrame(rows,columns=names)
    frame.to_csv(args.out/"change_scores.csv",index=False)
    scores,paired={},{}
    risks=names[-4:]
    for (scheme,method),part in frame.groupby(["scheme","method"]):
        # Each physical cut/end pair contributes once regardless of how many rotations were evaluated.
        obs=part.groupby(["held","fold","cut_group","end_group","clone"])[risks].mean()
        per_clone=obs.groupby(["held","clone"]).mean().groupby("clone").mean()
        means=per_clone.mean()
        scores.setdefault(scheme,{})[method]=dict(clones=len(per_clone),observations=len(obs),
            cut_rmse=float(np.sqrt(means.cut_mse)),endpoint_rmse=float(np.sqrt(means.end_mse)),
            change_rmse=float(np.sqrt(means.change_mse)),mean_error_cross_product=float(means.error_cross_product),
            change_by_route_rmse={route:float(np.sqrt(v)) for route,v in obs.change_mse.groupby("held").mean().items()})
    for scheme,part in frame.groupby("scheme"):
        pivot=part.pivot(index=["held","fold","rotation","cut_group","end_group","clone","K","score_cells"],
                         columns="method",values="change_mse")
        if pivot.isna().any().any():
            raise ValueError("Comparators do not share evaluation rows or budgets")
        for own,other in (("scalar_count","scalar_zero"),("scalar_count","scalar_unshrunk"),
                          ("scalar_count","scalar_only_A"),("scalar_count","persist_count"),
                          ("scalar_count","direct16_common_cut"),("scalar_count","direct16"),
                          ("scalar_only_A","direct8"),("scalar_unshrunk","direct16"),
                          ("gated_count","gated_unshrunk")):
            delta=pivot[other]-pivot[own]
            by_group=delta.groupby(["held","cut_group","end_group","clone"]).mean()
            by_clone=by_group.groupby(["held","clone"]).mean().groupby("clone").mean()
            paired.setdefault(scheme,{})[own+"_vs_"+other]=dict(other_minus_own_change_mse=float(by_clone.mean()),
                        clones=len(by_clone),clone_wins=int((by_clone>1e-12).sum()),
                        clone_losses=int((by_clone< -1e-12).sum()),by_route={str(r):float(v)
                        for r,v in by_group.groupby("held").mean().items()})
    report=dict(scores=scores,paired=paired,coverage=coverage,
        primary="disjoint. Split the first 3K hashed cut cells into three equal bins. Two bins give K-cell "
                "marker measurements each and the third independently scores cut CDF. Rotate the three roles; "
                "average rotations before equal-clone risks. N<3 is ineligible. full_overlap instead reproduces "
                "the original 2*floor(N/2) marker observations and measures the cut CDF on all N cells.",
        estimand="Actual change = held endpoint CDF minus measured held cut CDF. Each predictor supplies its "
                 "own cut and endpoint values, both read in the identical six frozen threshold events. No held "
                 "cut CDF enters a forecast. Cut/end error cross-term is in MSE units. Change MSE = "
                 "cut MSE + endpoint MSE - 2*cross-product. Contrasting two suffix changes at the same cut "
                 "cancels that cut and reproduces the endpoint branch contrast, so it is not extra evidence.",
        comparators="State forecasts use the same endpoint-trained CDF reader at cut and endpoint. The "
                    "direct8/16 endpoint weights remain frozen. Their unconditioned-on-suffix cut head is a "
                    "ridge calibrated only to the existing reader applied to training measured pseudobulk "
                    "cut coordinates; empirical cut CDFs do not supervise it. direct8_common_cut uses the "
                    "same predicted cut as scalar_only_A; direct16_common_cut shares scalar_count's cut. "
                    "Persistence predicts zero change. The prior and A-only methods can ignore available markers; "
                    "the conditioning targets are 8/16 markers, CDF truth uses 64 disjoint score genes.",
        limits="Tests one 28-day transition per observed clone population. Cells are disjoint in the primary "
               "cut score but share a library. Calibrating the CDF reader only at endpoints may miscalibrate it "
               "at the cut. The disjoint design uses fewer observation cells than the full-budget sensitivity.")
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cells","run","distribution","split","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    main(parser.parse_args())
