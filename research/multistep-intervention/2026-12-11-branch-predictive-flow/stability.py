"""Post-hoc test of numerical error and expansivity in frozen CHLA-9 state flows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm

from verify_chla import affine, check, drugdiff, features, weights


def apply_map(x,m):
    return x@m[:-1,:-1]+m[-1,:-1]


def spectrum(m):
    return float(np.linalg.svd(m,compute_uv=False)[0])


def operators(f,field,p,train_rows,starts,line):
    n = starts.shape[1]
    B = f[field+"_coef"]/f[field+"_scale"][:,None]
    A = B[:n]+(p%2)*B[n+2:]
    b = f[field+"_bias"]-f[field+"_mean"]@B+(p%2)*B[n]+p/10.*B[n+1]
    g = np.zeros((n+1,n+1))
    g[:-1,:-1],g[-1,:-1] = A,b
    step = np.eye(n+1)+g/4.+g@g/32.
    maps = {"rk2":np.linalg.matrix_power(step,4),"exact":expm(g)}
    rate = float(np.linalg.eigvalsh((A+A.T)/2)[-1])
    gap = max(rate,0.)
    details = dict(A=A,b=b,source_rows=train_rows,logarithmic_norm=np.array(rate))
    if len(train_rows):
        anchor = weights(line[train_rows])@starts[train_rows]
        clipped = g.copy()
        clipped[:-1,:-1] -= gap*np.eye(n)
        clipped[-1,:-1] += gap*anchor
        check(anchor@A+b,anchor@clipped[:-1,:-1]+clipped[-1,:-1])
        maps["nonexp"] = expm(clipped)
        assert spectrum(maps["nonexp"][:-1,:-1]) < 1.+1e-8
        details.update(anchor=anchor,clipped_A=clipped[:-1,:-1],clipped_b=clipped[-1,:-1])
    for name,m in maps.items():
        if not np.isfinite(m).all():
            raise FloatingPointError(f"Nonfinite transition in {field}, stage {p}, integrator {name}")
        details["map_"+name] = m
    return maps,details


def summarize(frame):
    if not len(frame):
        return {"windows":0}
    # Each physical lineage then each supported stage within that lineage has equal weight.
    # In the functional metric a pair contributes one entry to each constituent lineage.
    frame = frame.copy()
    denom = frame.groupby(["lineage","phase"]).loss.transform("size")
    stage_count = frame.groupby("lineage").phase.transform("nunique")
    frame["contribution"] = frame.loss/(denom*stage_count*frame.lineage.nunique())
    line = frame.groupby(["lineage","phase"]).loss.mean().groupby("lineage").mean()
    value = frame.contribution.sum()
    check(value,line.mean())
    byfold = frame.groupby("fold").contribution.sum().sort_values(ascending=False)
    heavy = []
    for k,v in byfold.head(5).items():
        units = frame[frame.fold==k]
        heavy.append(dict(fold=int(k),observed_lineages=sorted(set(map(int,units.lineage))),
                          stages=sorted(set(map(int,units.phase))),fraction_of_macro_mse=float(v/value) if value else 0.))
    return dict(rmse=float(np.sqrt(value)),folds=frame.fold.nunique(),windows=len(frame.drop_duplicates(["lineage","phase"])),
                per_lineage_rmse={str(int(k)):float(np.sqrt(v)) for k,v in line.items()},largest_contributors=heavy)


def experiment(d,root,out,ref):
    out.mkdir(parents=True,exist_ok=True)
    z = d["static_z"].astype(float)
    raw = d["rna"][:,d["observed"]].astype(float)
    X = z[d["start"]]
    phases,line = d["phase"],d["lineage"]
    scores,stats,errors = [],[],[]
    direct_supported = set()
    for j,file in enumerate(sorted(root.glob("fold_*.npz"))):
        with np.load(file,allow_pickle=False) as arc:
            if "future_direct_rna" in arc.files:
                direct_supported.add(j)
            keys = [k for k in arc.files if k.startswith(("reader_","rna_reader_","plain_field_","branch_field_"))
                    or k in ("train","test","future_rows","future_sample","truth","plain_open","branch_open",
                             "change_plain_open","change_branch_open","change_truth")]
            f = {k:arc[k] for k in keys}
        tr,te = f["train"],f["test"]
        assert not set(line[tr])&set(line[te])
        ph = phases[te]
        pos = np.array([np.flatnonzero(te==r).item() for r in f["future_rows"]],int)
        truth_change = raw[f["future_sample"]]-raw[d["mid"][te[pos]]]
        if len(pos):
            check(truth_change,f["change_truth"])
        truth_menu = d["replicates"][te].mean(2)
        check(truth_menu,f["truth"])
        saved = dict(train=tr,test=te,future_rows=te[pos],future_sample=f["future_sample"],actual_change=truth_change)
        def score(field,method,metric,row,value):
            scores.append((field,method,metric,j,int(row),int(line[row]),int(phases[row]),float(value)))
        for r,e in zip(te[pos],(truth_change**2).mean(1)):
            score("reference","zero","rna_change",r,e)
        for tag in ("plain","branch"):
            maps = {}
            clocks = np.unique(np.r_[ph,ph[pos]+1])
            for p in clocks:
                train_rows = tr[phases[tr]%2==p%2]
                maps[p],info = operators(f,tag+"_field",p,train_rows,X,line)
                for name,a in info.items():
                    saved[f"{tag}_s{p}_{name}"] = a
                for method,M in maps[p].items():
                    stats.append((j,tag,int(p),method,len(train_rows),float(info["logarithmic_norm"]),
                                  spectrum(M[:-1,:-1]),spectrum(M[:-1,:-1]-maps[p]["exact"][:-1,:-1]),
                                  float(np.linalg.norm(M[-1,:-1]-maps[p]["exact"][-1,:-1]))))
            result = {}
            for method in ("rk2","exact","nonexp"):
                cut = np.full_like(X[te],np.nan)
                for p in np.unique(ph):
                    if method in maps[p]:
                        cut[ph==p] = apply_map(X[te[ph==p]],maps[p][method])
                menu = affine(f,"reader",features(cut,ph))
                if method=="rk2":
                    check(menu,f[tag+"_open"])
                for p in np.unique(ph):
                    a,b = np.flatnonzero(ph==p)
                    if np.isfinite(menu[[a,b]]).all():
                        residual = (menu[a]-menu[b])-(truth_menu[a]-truth_menu[b])
                        energy = np.mean(drugdiff(residual)**2)
                        for r in te[[a,b]]:
                            score(tag,method,"action_double_difference",r,energy)
                future = np.full_like(cut[pos],np.nan)
                for p in np.unique(ph[pos]+1):
                    idx = np.flatnonzero(ph[pos]+1==p)
                    if method in maps[p]:
                        future[idx] = apply_map(cut[pos[idx]],maps[p][method])
                change = affine(f,"rna_reader",future)-affine(f,"rna_reader",cut[pos])
                if method=="rk2" and len(pos):
                    check(change,f["change_"+tag+"_open"])
                valid = np.isfinite(change).all(1)
                for r,e in zip(te[pos[valid]],((change[valid]-truth_change[valid])**2).mean(1)):
                    score(tag,method,"rna_change",r,e)
                for key,v in (("cut",cut),("menu",menu),("future",future),("change",change)):
                    saved[tag+"_"+method+"_"+key] = v
                result[method] = cut,future,change
            for level,rk,ex in zip(("cut","future","change"),result["rk2"],result["exact"]):
                if len(rk):
                    errors.append((j,tag,level,float(np.sqrt(np.mean((rk-ex)**2))),float(np.max(np.abs(rk-ex)))))
        np.savez_compressed(out/file.name,**saved)
    all_scores = pd.DataFrame(scores,columns=["field","method","metric","fold","row","lineage","phase","loss"])
    all_scores.to_csv(out/"unit_losses.csv",index=False)
    op = pd.DataFrame(stats,columns=["fold","field","phase","method","training_same_type","logarithmic_norm",
                                     "max_singular","linear_norm_difference_from_exact","intercept_distance_from_exact"])
    op.to_csv(out/"operators.csv",index=False)
    numerical = pd.DataFrame(errors,columns=["fold","field","level","rmse_rk2_minus_exact","max_abs_rk2_minus_exact"])
    numerical.to_csv(out/"integration_errors.csv",index=False)
    ans = {}
    for metric,table in all_scores.groupby("metric"):
        ans[metric] = {}
        for tag in ("plain","branch"):
            here = table[table.field==tag]
            common = here[here.method=="nonexp"][["fold","row"]].drop_duplicates()
            views = {"full_original":here[here.method=="rk2"],
                     "common_support":here.merge(common,on=["fold","row"])}
            combined = {}
            for label,view in views.items():
                combined[label] = {k:summarize(g) for k,g in view.groupby("method")}
            expected = (ref["future_rna_rmse"]["change_"+tag+"_open"] if metric=="rna_change"
                        else ref["scores"][tag+"_open"]["lineage_by_action_rmse"])
            check(combined["full_original"]["rk2"]["rmse"],expected)
            combined["original_summary_rmse"] = expected
            combined["lost_fold_rows_for_missing_training_anchor"] = len(views["full_original"])-len(common)
            if metric=="rna_change":
                zero = table[table.field=="reference"]
                combined["matched_zero_change_rmse"] = summarize(zero.merge(common,on=["fold","row"]))["rmse"] if len(common) else None
                check(summarize(zero)["rmse"],ref["future_rna_rmse"]["change_zero"])
                original_direct = here[(here.method=="rk2") & here.fold.isin(direct_supported)]
                if len(original_direct):
                    source = ref["future_direct_supported_only_rmse"]
                    check(summarize(original_direct)["rmse"],source["change_"+tag+"_open"])
                    check(summarize(zero[zero.fold.isin(direct_supported)])["rmse"],source["change_zero"])
                    subset = common[common.fold.isin(direct_supported)]
                    direct_entries = here.merge(subset,on=["fold","row"])
                    combined["direct_supported_common"] = {k:summarize(g) for k,g in direct_entries.groupby("method")}
                    combined["direct_supported_common"]["zero"] = summarize(zero.merge(subset,on=["fold","row"]))
                    combined["original_direct_supported_rmse"] = source["change_"+tag+"_open"]
                    combined["original_direct_supported_zero_rmse"] = source["change_zero"]
            ans[metric][tag] = combined
    ans["operator_summary"] = {}
    for (tag,method),g in op.groupby(["field","method"]):
        worst = g.loc[g.max_singular.idxmax()]
        ans["operator_summary"][tag+"_"+method] = dict(max_singular=float(worst.max_singular),fold=int(worst.fold),
                phase=int(worst.phase),median_singular=float(g.max_singular.median()),
                positive_logarithmic_norm_fold_stages=int((g.logarithmic_norm>0).sum()),fold_stages=len(g))
    ans["rk2_minus_exact"] = {}
    for (tag,level),g in numerical.groupby(["field","level"]):
        worst = g.loc[g.max_abs_rk2_minus_exact.idxmax()]
        ans["rk2_minus_exact"][tag+"_"+level] = dict(median_fold_rmse=float(g.rmse_rk2_minus_exact.median()),
                   max_abs=float(worst.max_abs_rk2_minus_exact),worst_fold=int(worst.fold))
    return ans


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("panel","run","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    a = ap.parse_args()
    if a.out.resolve()==a.run.resolve():
        raise ValueError("The stability products require a different output directory from the original experiment.")
    ref = json.loads((a.run/"summary.json").read_text())
    digest = sha256(a.panel.read_bytes()).hexdigest()
    assert digest==ref["panel_sha256"]
    with np.load(a.panel,allow_pickle=False) as panel:
        d = {k:panel[k] for k in ("phase","lineage","start","mid","rna","observed","replicates","static_z")}
    report = dict(panel_sha256=digest,script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  status="Post-hoc diagnostic on an exposed panel. No tuning or validation of a replacement intervention model.",
                  operator="Row convention. Drift A' = A - positive_part(max_eigenvalue(sym(A))) I. Intercept b' = b + (A-A') applied at the training start anchor. Anchor averages same VDC/EC class training origins, lineage-balanced. Unsupported anchors are omitted only from the restricted comparison.",
                  metrics="RNA change uses predicted RNA end minus predicted RNA cut versus both measured nodes. Drug contrasts use real 48-drug menu and matched-stage held lineage pairs. First equalize overlapping folds in a lineage-stage, then stages within lineage, then lineages. Fold contributions sum to macro MSE.")
    a.out.mkdir(parents=True,exist_ok=True)
    for label in ("leave_lineages_and_cycle","past_only"):
        report[label] = experiment(d,a.run/label,a.out/label,ref[label])
    (a.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
