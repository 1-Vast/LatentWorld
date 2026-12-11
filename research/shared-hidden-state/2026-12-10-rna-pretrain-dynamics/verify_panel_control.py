"""Independent checks for two eight-gene checkpoint panels on an identical non-panel endpoint."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from verify import balance, check_fit, require
from verify_capacity import step, donors, residual
from verify_joint import archive, compare
from verify_observe import check_rows, direct, gain_fit, metrics, variance_panel


CATALOG_SHA="93ca014b5d7ebf40824979735530aabbda70a8d8008252f53c6189a27fd960c6"


def catalog(path,features):
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest==CATALOG_SHA,"catalog mismatch with original training gene-selection receipt")
    with path.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    ids=[r["gene_id"] for r in rows]
    symbols=np.array([r["gene_symbol"] for r in rows])
    require(len(set(ids))==len(set(symbols))==2048,"training vocabulary must be one-to-one")
    np.testing.assert_array_equal(ids,features)
    mt=np.array([s.startswith("MT-") for s in symbols])
    require(int(mt.sum())==13,"expected 13 mitochondrial-encoded protein genes in this catalog")
    return symbols,mt


def recompute(d,basep,cw,w,p,summary,i,j,measured_axes,score_mask):
    np.testing.assert_array_equal(w["score_support"],score_mask)
    np.testing.assert_array_equal(p["score_support"],score_mask)
    np.testing.assert_array_equal(p["panel_indices"],measured_axes)
    np.testing.assert_array_equal(w["panel_indices"],measured_axes)
    np.testing.assert_array_equal(p["feature_names"][measured_axes],w["panel_names"])
    np.testing.assert_array_equal(w["panel_names"],p["panel_names"])
    rows=np.arange(len(i));group=d["group_id"][i];traj=d["trajectory_id"][i]
    split=d["split"][i];tr=rows[split=="train"];va=rows[split=="val"]
    np.testing.assert_array_equal(tr,w["train_windows"]);np.testing.assert_array_equal(va,w["validation_windows"])
    study=np.searchsorted(cw["studies"],d["background_id"][i])
    require(set(np.unique(d["group_id"][i[tr]] )).isdisjoint(d["group_id"][i[va]]),"validation units")
    mid=basep["predict4_mid_z"]
    slope,bias,ref=cw["predict4_reader_slope"],cw["predict4_reader_bias"],cw["rna_reference"]
    stage=cw["stage_index"]
    measured=d["source_rna"][np.ix_(j,measured_axes)]
    forecast=mid@slope[:,measured_axes]+bias[measured_axes]+ref[np.ix_(stage[j],measured_axes)]
    compare(p["measured_panel"],measured,"only this eight-gene panel observed",2e-8)
    compare(p["forecast_panel"],forecast,"blind midpoint panel",2e-8)
    innovation=measured-forecast
    target=basep["predict4_true_mid_z"][tr]-mid[tr]
    q=balance(study[tr],group[tr],traj[tr]);v=balance(study[va],group[va],traj[va])
    compare(w["gain_fit_weight"],q,"calibration training weights",2e-9)
    t=d["source_time_hours"][j]/cw["time_unit"][study]
    h=d["elapsed_hours"][j]/cw["time_unit"][study]
    def end(z,r):
        result=step(cw,"predict4",z,t[r],h[r],study[r],len(cw["studies"]))
        rna=result@slope+bias+ref[stage[len(d["split"])+j[r]]]
        return result,np.where(cw["support"][study[r]],rna,np.nan)
    grid=np.array([.001,.01,.1,1.,10.])
    losses=[]
    for reg in grid:
        gain=gain_fit(innovation[tr],target,q,reg)
        _,pred=end(mid[va]+gain(innovation[va]),va)
        eligible=score_mask[study[va]]
        err=np.where(eligible,pred-d["target_rna"][j[va]],0.)
        losses.append(v@np.sqrt((err**2).sum(1)/eligible.sum(1)))
    compare(w["validation_grid"],np.column_stack((grid,losses)),"common eligible validation endpoints",2e-9)
    alpha=grid[np.argmin(losses)]
    require(w["selected_penalty"]==summary["selected_penalty"]==alpha,"gain selection")
    check_fit(w,"gain",innovation[tr],target,q,alpha)
    check_fit(w,"fixed",innovation[tr],target,q,.1)
    gain=gain_fit(innovation[tr],target,q,alpha)
    fixed=gain_fit(innovation[tr],target,q,.1)
    stage_obs=np.empty_like(innovation)
    for k in np.unique(stage[j]):
        use=tr[stage[j[tr]]==k]
        stage_obs[stage[j]==k]=np.average(innovation[use],axis=0,weights=balance(group[use],traj[use]))
    compare(p["stage_innovation"],stage_obs,"training-stage observations",2e-9)
    donor=p["donor_window"]
    np.testing.assert_array_equal(donor,basep["donor_window"])
    exchange=donors(d,i,j,donor)
    sw=np.full_like(innovation,np.nan);ok=donor>=0
    sw[ok]=measured[donor[ok]]-forecast[ok]
    for k,z in (("blind",mid),("stage",mid+gain(stage_obs)),("swap",mid+gain(sw)),
                ("fixed",mid+fixed(innovation)),("update",mid+gain(innovation))):
        zz,y=end(z,rows)
        for field,value in (("_mid_z",z),("_end_z",zz),("_rna",y)):
            compare(p[k+field],value,k+field,2e-8)
    compare(p["fullrestart_rna"],basep["predict4_restart_rna"],"separate full-information reference",2e-8)
    return measured,exchange


def paired(p,rr,axes,method):
    if method=="swap":
        rr=rr & (p["donor_window"]>=0)
    pred=p[method+"_rna"][rr][:,axes]
    y=p["end_rna"][rr][:,axes]
    require(np.isfinite(pred).all(),"missing paired prediction")
    g=p["group_id"][rr];tr=p["trajectory_id"][rr];q=balance(g,tr)
    _,stratum=np.unique(p["schedule"][rr],axis=0,return_inverse=True)
    err=pred-y
    delta=residual(pred,stratum,q)-residual(y,stratum,q)
    e=(err**2).mean(1)
    v=q@(delta**2).mean(1)
    null=q@(residual(y,stratum,q)**2).mean(1)
    macro={"rmse":q@np.sqrt(e),"mse":q@e,"within_mse":v,"within_r2":1-v/null if null else None}
    pools={k:(int((g==k).sum()),float(np.average(np.sqrt(e[g==k]),weights=q[g==k]))) for k in np.unique(g)}
    return macro,pools


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("edges","joint","capacity","catalog","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    args=cli.parse_args()
    summary=json.loads((args.out/"summary.json").read_text(encoding="utf8"))
    parent=json.loads((args.capacity/"summary.json").read_text(encoding="utf8"))
    for path,expected in ((args.edges,summary["edge_sha256"]),(args.joint/"weights.npz",parent["joint_weights_sha256"])):
        require(hashlib.sha256(path.read_bytes()).hexdigest()==expected,"input identity")
    d=archive(args.edges);cw=archive(args.capacity/"weights.npz");basep=archive(args.capacity/"predictions.npz")
    symbols,mt=catalog(args.catalog,d["feature_names"])
    require(summary["catalog_sha256"]==CATALOG_SHA,"summary catalog signature")
    native,var=variance_panel(d,cw)
    shared=cw["shared_axes"]
    elig=[g for g in range(len(shared)) if not mt[shared[g]]]
    sel=sorted(elig,key=lambda k:(-var[k],shared[k]))[:8]
    panels={"original":native,"nonmt":shared[sel]}
    require(mt[native].all() and not mt[panels["nonmt"]].any(),"mitochondrial prefix classification")
    require(summary["shared_mt_candidates"]==int(mt[shared].sum()),"common measured mitochondrial candidates")
    exclude=np.union1d(*panels.values())
    require(len(exclude)==16,"distinct excluded markers")
    np.testing.assert_array_equal(summary["excluded_indices"],exclude)
    np.testing.assert_array_equal(summary["excluded_gene_ids"],d["feature_names"][exclude])
    mask=cw["support"].copy();mask[:,exclude]=False
    verified={};captures={};exchange=None
    for name,panel in panels.items():
        folder=args.out/name
        rep=json.loads((folder/"summary.json").read_text(encoding="utf8"))
        w=archive(folder/"weights.npz");p=archive(folder/"predictions.npz")
        entries=summary["panels"][name]
        np.testing.assert_array_equal([row["index"] for row in entries],panel)
        np.testing.assert_array_equal([row["gene_symbol"] for row in entries],symbols[panel])
        np.testing.assert_array_equal([row["gene_id"] for row in entries],d["feature_names"][panel])
        compare([row["training_variance"] for row in entries],var[np.searchsorted(shared,panel)],"panel ranking",2e-8)
        compare(w["shared_training_variance"],var,"all training variance scores",2e-8)
        np.testing.assert_array_equal(rep["panel_indices"],panel)
        i,j=check_rows(d,basep,p)
        for key in ("group_id","trajectory_id","split","end_rna","background_id","source_rna","common_rna","direct_rna"):
            np.testing.assert_array_equal(p[key],basep[key])
        np.testing.assert_array_equal(p["schedule"],np.column_stack((d["source_time_hours"][i],d["elapsed_hours"][i],d["elapsed_hours"][j])))
        measured,exchange=recompute(d,basep,cw,w,p,rep,i,j,panel,mask)
        # The block fed to the direct model is eight columns; only validation
        # scoring uses the larger 16-gene exclusion shared by both panels.
        direct(d,cw,w,p,measured,i,j,exclude)
        verified[name]=metrics(p,rep,mask,cw["studies"])
        require(rep["scored_genes"]==summary["scored_genes"],"different target genes")
        require(rep["selected_penalty"]==summary["gain_penalty"][name],"reported gain selection")
        require(rep["direct_selection"]==summary["direct_selection"][name],"reported direct selection")
        captures[name]={k:p[k] for k in ("end_rna","blind_rna","fullrestart_rna","direct0_rna")}
        captures[name]["statistics"]={}
        for a,study in enumerate(cw["studies"]):
            for role,methods in summary["paired"][study].items():
                rr=(p["background_id"]==study)&(p["split"]==role)
                for key in methods:
                    captures[name]["statistics"][study,role,key]=paired(p,rr,mask[a],key)
        del p,w
    for key in ("end_rna","blind_rna","fullrestart_rna","direct0_rna"):
        compare(captures["original"][key],captures["nonmt"][key],"panel-independent "+key,2e-9)
    count=0
    for (study,role,key),(before,pool0) in captures["original"]["statistics"].items():
        after,pool1=captures["nonmt"]["statistics"][study,role,key]
        rec=summary["paired"][study][role][key]
        require(set(pool0)==set(pool1)==set(rec["by_pool"]),"paired cultures")
        for measure,x in before.items():
            y=after[measure]; report=rec["macro"][measure]
            if x is None:
                require(y is report["nonmt_minus_original"] is None,"undefined centered score")
            else:
                compare([x,y,y-x],[report["original"],report["nonmt"],report["nonmt_minus_original"]],"paired score",3e-8)
        for g,(n,x) in pool0.items():
            m,y=pool1[g]; r=rec["by_pool"][g]
            require(n==m==r["n"],"matched windows")
            compare([x,y,y-x],[r["original_rmse"],r["nonmt_rmse"],r["nonmt_minus_original_rmse"]],"paired culture",2e-9)
        count+=1
    receipt={"verified":True,"catalog_sha256":CATALOG_SHA,"symbol_prefix":"case-sensitive MT-",
             "panels":{k:symbols[v].tolist() for k,v in panels.items()},"input_genes_per_panel":8,
             "excluded_union":len(exclude),"endpoint_genes":summary["scored_genes"],
             "individual_score_records":verified,"paired_score_records":count,"swaps":exchange,
             "scope":"A post-hoc panel substitution on previously evaluated validation and test culture pools."}
    (args.out/"panel_control_verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
