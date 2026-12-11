"""Replay frozen sibling-well updates across separate technical columns on a CHLA-9 plate."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sibling_update as sibling
import transfer as base


R_CODE = ("https://github.com/kxlinr/ews-signatures/blob/cf3339178d4cae794a6603638d886bdce3169915/"
          "Scripts/2.%20collateral_screen_analysis.Rmd#L150-L194")


def frozen(f, name, keys):
    return {k:f[name+"_"+k] for k in keys}


def direct(f, name, blocks, rows):
    keys = ["rows","bias","dual"]
    for k in range(len(blocks)):
        keys.extend((f"m{k}",f"s{k}"))
    return base.direct_predict(frozen(f,name,keys),blocks,rows)


def replay(d, z0, raw0, mean, f):
    tr,te,a,b = (f[k] for k in ("train","test","a","b"))
    phase,line = d["phase"],d["lineage"]
    reps = d["replicates"]
    ya = reps[te][:,a,:]
    yb = reps[te][:,b,:]
    np.testing.assert_array_equal(ya,f["a_technical_values"])
    np.testing.assert_allclose(yb.mean(2),f["truth"])
    assert not np.intersect1d(a,b).size and not np.intersect1d(tr,te).size
    donor = np.array([np.flatnonzero(te==r).item() for r in f["donor"]])
    np.testing.assert_array_equal(phase[te],phase[te][donor])
    assert np.all(line[te]!=line[te][donor])
    keys = ("mean","scale","bias","coef")
    field,reader,midreader = (frozen(f,k,keys) for k in ("field","reader","midreader"))
    result = dict(train=tr,test=te,donor=f["donor"],a=a,b=b,observed_a_replicates=ya,truth_b_replicates=yb)
    fr = f["future_rows"]
    pos = np.array([np.flatnonzero(te==r).item() for r in fr],int)
    result.update(future_rows=fr,future_target_ids=f["future_target_ids"],
                  future_direct_supported=f["future_direct_supported"])
    if len(fr):
        result.update(future_phase=f["future_phase"],future_truth_rna=f["future_truth_rna"],future_truth_z=f["future_truth_z"])
    predictions, future = {}, {}
    for rotation in range(3):
        # Keep every training support vector at its original three-column mean.
        measured = mean[:,a].copy()
        measured[te] = ya[:,:,rotation]
        np.testing.assert_array_equal(measured[tr],mean[np.ix_(tr,a)])
        innovation = measured[te]-f["forecast_a"]
        delta = (innovation/f["gain_scale"])@f["gain_coef"]
        states = {"open":f["open_z"],"update":f["open_z"]+delta,"swap":f["open_z"]+delta[donor]}
        pred = {m:base.apply(reader,base.conditioned(z,phase[te]))[:,b] for m,z in states.items()}
        pred["bypass"] = f["open_b"]+(innovation/f["bypass_scale"])@f["bypass_coef"]
        designs = {kind:sibling.direct_blocks(z0,raw0,measured,phase,kind) for kind in ("a_only","source_a")}
        for kind,blocks in designs.items():
            pred["direct_"+kind] = direct(f,"direct_"+kind,blocks,te)
        for name,value in pred.items():
            predictions.setdefault(name,[]).append(value)
        if len(fr):
            nxt = {}
            for name,z in states.items():
                future_z = base.propagate(z[pos],f["future_phase"],field)
                nxt[name] = future_z,base.apply(midreader,future_z)
            if bool(f["future_direct_supported"]):
                values = direct(f,"future_direct",designs["source_a"],fr)
                nxt["direct"] = values[:,raw0.shape[1]:],values[:,:raw0.shape[1]]
            for name,(z,rna) in nxt.items():
                future.setdefault(name+"_z",[]).append(z)
                future.setdefault(name+"_rna",[]).append(rna)
    # These maps are affine in the observed panel at the fixed phase. The
    # prediction mean over three rotations must reproduce the archived fit.
    for name,values in predictions.items():
        result[name+"_b"] = np.stack(values)
        np.testing.assert_allclose(result[name+"_b"].mean(0),f[name+"_b"],rtol=1e-8,atol=1e-10)
    for name,values in future.items():
        key = "future_"+name
        result[key] = np.stack(values)
        np.testing.assert_allclose(result[key].mean(0),f[key],rtol=1e-8,atol=1e-10)
    return result,list(predictions),[k[:-4] for k in future if k.endswith("_rna")]


def loss(predicted, observed):
    residual = predicted-observed
    # All unordered pairs of held drugs after differencing the two lineages.
    a,b = np.triu_indices(len(residual),k=1)
    value = float(np.mean((residual[a]-residual[b])**2))
    np.testing.assert_allclose(value,base.branch_mse(residual),rtol=1e-9,atol=1e-12)
    return value


def score_fold(d, f, r, names, future_names, fold, pairs, rna):
    te = r["test"]
    for p in np.unique(d["phase"][te]):
        rows = np.flatnonzero(d["phase"][te]==p)
        i,j = sorted(rows,key=lambda k:d["lineage"][te[k]])
        line1,line2 = d["lineage"][te[[i,j]]]
        actual = (r["truth_b_replicates"][i]-r["truth_b_replicates"][j]).T
        target_scatter = {}
        for name in names:
            estimate = r[name+"_b"][:,i]-r[name+"_b"][:,j]
            same,other = [],[]
            for ar in range(3):
                remote = [v for v in range(3) if v!=ar]
                match = loss(estimate[ar],actual[ar])
                apart = np.mean([loss(estimate[ar],actual[v]) for v in remote])
                averaged = loss(estimate[ar],actual[remote].mean(axis=0))
                if ar in target_scatter:
                    np.testing.assert_allclose(apart-averaged,target_scatter[ar],rtol=1e-8,atol=1e-12)
                target_scatter[ar] = apart-averaged
                same.append(match);other.append(apart)
                for label,value in (("same_single_B",match),("other_single_B",apart),("other_two_B_mean",averaged)):
                    pairs.append((fold,p,line1,line2,ar+1,label,name,value))
            if name=="open":
                np.testing.assert_allclose(np.mean(same),np.mean(other),rtol=1e-10,atol=1e-12)
            ref = f[name+"_b"][i]-f[name+"_b"][j]
            pairs.append((fold,p,line1,line2,0,"original_three_A_three_B",name,loss(ref,actual.mean(0))))
    fr = r["future_rows"]
    for name in future_names:
        for kind in ("rna","z"):
            key = "future_"+name+"_"+kind
            target = r["future_truth_"+kind]
            values = np.concatenate((f[key][None],r[key]),axis=0)
            ms = np.mean((values-target)**2,axis=2)
            drift = np.mean((values-f[key])**2,axis=2)
            for ar in range(4):
                for n,row in enumerate(fr):
                    rna.append((fold,row,d["lineage"][row],d["phase"][row],r["future_phase"][n],
                                bool(r["future_direct_supported"]),name,kind,ar,float(ms[ar,n]),float(drift[ar,n])))


def paired_summary(df):
    # Equalize technical rotations and repeated fits, then compare both sides
    # as physical lineage-stage units before giving lineages equal influence.
    unit = df.groupby(["target_budget","method","phase","left","right"],as_index=False).mse.mean()
    sides = pd.concat([unit.rename(columns={who:"lineage"})[["target_budget","method","phase","lineage","mse"]]
                       for who in ("left","right")])
    agg = sides.groupby(["target_budget","method","lineage","phase"]).mse.mean().groupby(level=[0,1,2]).mean()
    tab = agg.groupby(level=[0,1]).mean().unstack()
    record = {}
    for budget,x in tab.iterrows():
        record[budget] = dict(rmse=np.sqrt(x).to_dict(),mse=x.to_dict(),
                              update_minus_reference_mse={q:float(x["update"]-x[q]) for q in x.index if q!="update"},
                              update_minus_reference_rmse={q:float(np.sqrt(x["update"])-np.sqrt(x[q])) for q in x.index if q!="update"})
    same,other = (record[k]["update_minus_reference_mse"] for k in ("same_single_B","other_single_B"))
    record["separation_penalty_on_update_relative_mse"] = {m:other[m]-same[m] for m in same}
    return record


def future_summary(df):
    if df.empty:
        return {}
    result = {}
    for subset,v in (("all",df),("direct_comparable",df[df.direct_supported])):
        if v.empty:
            continue
        work = v.assign(assay=np.where(v.a_rotation==0,"three_A","one_A"))
        unit = work.groupby(["assay","method","readout","lineage","phase"])[["mse","vs_original_mse"]].mean()
        macro = np.sqrt(unit.groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean())
        result[subset] = {"/".join(k):dict(rmse=float(v["mse"]),prediction_change_rms=float(v["vs_original_mse"]))
                          for k,v in macro.iterrows()}
    return result


def main(args):
    with np.load(args.populations,allow_pickle=False) as src:
        d = {k:src[k] for k in ("phase","lineage","replicates","rna","observed","static_z","start")}
    prior = json.loads((args.run/"summary.json").read_text())
    if prior["population_sha256"]!=base.sha(args.populations):
        raise ValueError("Sibling fits and technical replicates use different population archives")
    assert d["replicates"].shape[2]==3
    z0,raw0 = d["static_z"][d["start"]],d["rna"][:,d["observed"]][d["start"]].astype(float)
    mean = d["replicates"].mean(2)
    report = dict(population_sha256=prior["population_sha256"],normalization=R_CODE,
                  technical_design="A and B are different drug wells even in the same column group. All three groups share the lineage plate. value_norm=(raw-STS_rep)/DMSO_rep; EC1 R1-R7 divide by the common plate maximum.",
                  target_budgets="Same-single vs other-single fixes one B measurement per prediction error. Off-diagonal alternatives are scored separately and averaged. Other-two-mean scores the mean of two held B columns.",
                  interpretation="Positive separation_penalty_on_update_relative_mse means the update's advantage over that method is smaller with separated technical columns.")
    for mode in ("leave_lineages_and_cycle","past_only"):
        report[mode] = {}
        for direction in ("even_to_odd","odd_to_even"):
            source = args.run/mode/direction; output = args.out/mode/direction
            output.mkdir(parents=True,exist_ok=True)
            folds = sorted(source.glob("fold_*.npz"))
            assert len(folds)==prior[mode]["folds"] and len(folds)>0
            pairs,rna = [],[]
            for fold,path in enumerate(folds):
                with np.load(path,allow_pickle=False) as archive:
                    f = dict(archive)
                r,names,future = replay(d,z0,raw0,mean,f)
                score_fold(d,f,r,names,future,fold,pairs,rna)
                np.savez_compressed(output/path.name,**r)
            df = pd.DataFrame(pairs,columns=["fold","phase","left","right","a_rotation","target_budget","method","mse"])
            rf = pd.DataFrame(rna,columns=["fold","row","lineage","phase","target_phase","direct_supported","method","readout",
                                          "a_rotation","mse","vs_original_mse"])
            df.to_csv(output/"paired_losses.csv.gz",index=False)
            rf.to_csv(output/"future_losses.csv.gz",index=False)
            result = dict(folds=len(folds),all=paired_summary(df),future=future_summary(rf))
            without = df[df.phase!=base.STAGES.index("ec1")]
            if len(without):
                result["excluding_ec1"] = paired_summary(without)
            # The frozen three-A/three-B comparator must reproduce the original analysis.
            historical = prior[mode][direction]["scores"]
            for name,rmse in result["all"]["original_three_A_three_B"]["rmse"].items():
                np.testing.assert_allclose(rmse,historical[name]["lineage_by_action_rmse"],rtol=1e-8,atol=1e-10)
            report[mode][direction] = result
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("populations","run","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
