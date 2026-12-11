"""Validation-selected population mechanism pilot on a pre-audited local archive.

python -m lcw_research.run_archive --archive fold.npz --manifest fold.json --out new_run
This fits no Transformer and requires no GPU. Real data are NEVER auto-downloaded.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import platform
import time
import numpy as np
from .archive import EndpointArchive
from .susceptibility import SharedSusceptibility, altered_reference
from .baselines import ContrastRidge, ContrastKernelRidge, contrast_features


def macro_rmse(pred, true, unit_ids):
    error = np.sqrt(np.mean((np.asarray(pred)-np.asarray(true))**2, axis=1))
    groups = defaultdict(list)
    for unit, value in zip(unit_ids, error):
        groups[unit].append(float(value))
    return float(np.mean([np.mean(v) for v in groups.values()]))


def run(archive: EndpointArchive, out, *, alphas=(0.001, 0.1, 10.0), seed=71):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new run directory; original experiments are never overwritten")
    if any(not np.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError("Positive preregistered alpha grid required")
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    d, m = archive.arrays, archive.manifest
    train, val, test = [archive.indices(s) for s in ("train", "validation", "test")]
    units = np.asarray([r["unit_id"] for r in m["records"]])
    mu, cov, q = d["source_mean"], d["source_covariance"], archive.contrasts
    c = d.get("contexts")
    spatial = d.get("spatial_cross")
    dy = d["target_mean"]-mu
    drna = d["target_rna_mean"]-d["source_rna_mean"]
    y = d["target_rna_mean"]
    weights = archive.unit_weights(train)
    weights /= weights.sum()
    rows, selections, rank_records, predictions = [], [], {}, {}
    def context(ids):
        return None if c is None else c[ids]
    def fit_sus(ids, current_cov, current_spatial, alpha, **kwargs):
        model = SharedSusceptibility(alpha=alpha, include_spatial=current_spatial is not None,
                   coordinate_id=m["coordinate_id"], action_schema_id=m["action_schema_id"])
        model.fit(current_cov[ids], q[ids], dy[ids], contexts=context(ids),
                  spatial=None if current_spatial is None else current_spatial[ids],
                  training_units=units[ids].tolist(), population_weights=archive.unit_weights(ids), **kwargs)
        return model
    def response(model, current_cov, current_spatial, ids):
        return model.predict(current_cov[ids], q[ids], contexts=context(ids),
                             spatial=None if current_spatial is None else current_spatial[ids])
    def select(candidates, arm):
        # candidates are (model/config, validation prediction); test is not touched.
        scored = [(macro_rmse(p, y[val], units[val]), idx) for idx, (_,p) in enumerate(candidates)]
        score, best = min(scored, key=lambda pair: (pair[0], pair[1]))
        selections.append({"arm":arm, "validation_rmse":score, "grid_index":best,
                           "n_candidates":len(candidates)})
        return candidates[best][0]
    # Population delta readout; no free intercept, so null action stays null.
    readout_trials = []
    for alpha in alphas:
        read = ContrastRidge(alpha).fit(dy[train], drna[train], sample_weights=weights)
        readout_trials.append((read, d["source_rna_mean"][val]+read.predict(dy[val])))
    readout = select(readout_trials, "target_delta_readout_diagnostic")
    # This uses VALIDATION true target only to select a readout, not the endpoint
    # test. It is a supervised train+validation stage with a separate held-out test.
    # Selection based on true deltas can favor an oracle readout: compare full-chain
    # validation-selected readouts as a required follow-up, do not claim final v5 fix.
    common = {"readout": "train-fitted delta Ridge; oracle-delta validation selection",
              "test_target_used_in_selection":False, "readout_is_experimental":True}
    predictions["persistence"] = d["source_rna_mean"][test]
    mean_delta = weights @ drna[train]
    predictions["global_training_mean_delta_weak"] = d["source_rna_mean"][test]+mean_delta*np.any(q[test]!=0,axis=1)[:,None]
    # A condition-specific mean is a strong single-action comparator. Unseen
    # descriptors get an explicit unavailable value, never a global fallback.
    known_conditions={}
    for i in train:
        key=(m["records"][int(i)]["action_id"],tuple(q[i]))
        known_conditions.setdefault(key,[]).append(int(i))
    seen_prediction=np.full_like(y[test],np.nan)
    for pos,i in enumerate(test):
        if np.all(q[i]==0):
            seen_prediction[pos]=d["source_rna_mean"][i]
            continue
        key=(m["records"][int(i)]["action_id"],tuple(q[i]))
        if key in known_conditions:
            ids=np.asarray(known_conditions[key]);local_w=archive.unit_weights(ids);local_w/=local_w.sum()
            seen_prediction[pos]=d["source_rna_mean"][i]+local_w@drna[ids]
    predictions["seen_condition_training_mean_delta"]=seen_prediction
    feature_sets = {
        "action_only_ridge":q,
        "rna_mean_action_ridge":contrast_features(d["source_rna_mean"],q,contexts=c),
        "program_mean_action_ridge":contrast_features(mu,q,contexts=c),
        "program_moments_action_ridge":contrast_features(mu,q,covariances=cov,contexts=c),
    }
    for name, features in feature_sets.items():
        candidates=[]
        for alpha in alphas:
            model=ContrastRidge(alpha).fit(features[train],drna[train],sample_weights=weights)
            candidates.append((model,d["source_rna_mean"][val]+model.predict(features[val])))
        model=select(candidates,name)
        predictions[name]=d["source_rna_mean"][test]+model.predict(features[test])
    # SAME information moment KRR plus RNA KRR, both weighted by biological unit.
    kernel_status="run_with_independent_unit_weights"
    tri=np.triu_indices(mu.shape[1])
    moment_state=np.column_stack([mu,cov[:,tri[0],tri[1]]])
    if c is not None:
        moment_state=np.column_stack([moment_state,c])
    rna_state=d["source_rna_mean"] if c is None else np.column_stack([d["source_rna_mean"],c])
    for name,states in (("rna_contrast_krr",rna_state),("moment_contrast_krr",moment_state)):
        candidates=[]
        for alpha in alphas:
            model=ContrastKernelRidge(alpha).fit(states[train],q[train],drna[train],sample_weights=weights)
            candidates.append((model,d["source_rna_mean"][val]+model.predict(states[val],q[val])))
        model=select(candidates,name)
        predictions[name]=d["source_rna_mean"][test]+model.predict(states[test],q[test])
    cov_arms={"full_source_covariance":cov,
              "diagonal_covariance":np.asarray([np.diag(np.diag(s)) for s in cov]),
              "pooled_train_covariance":np.repeat(np.sum(weights[:,None,None]*cov[train],axis=0)[None],len(cov),axis=0)}
    full_model=None
    for name, current_cov in cov_arms.items():
        candidates=[]
        for alpha in alphas:
            model=fit_sus(train,current_cov,None,alpha)
            predicted=d["source_rna_mean"][val]+readout.predict(response(model,current_cov,None,val))
            candidates.append((model,predicted))
        model=select(candidates,name)
        predictions[name]=d["source_rna_mean"][test]+readout.predict(response(model,current_cov,None,test))
        rank_records[name]=model.rank_certificate_
        if name=="full_source_covariance":full_model=model
    # Retrained deletion and structure replacement keep the same readout and q.
    for name, mode, ref in (("zero_mechanism_refit","zero",None),
                            ("permuted_mechanism_refit_nuisance","frozen",altered_reference(full_model.export_reference(),"permuted",seed=seed)),
                            ("random_frozen_mechanism_refit_nuisance","frozen",altered_reference(full_model.export_reference(),"random_frozen",seed=seed))):
        candidates=[]
        for alpha in alphas:
            model=fit_sus(train,cov,None,alpha,mode=mode,reference=ref)
            candidates.append((model,d["source_rna_mean"][val]+readout.predict(response(model,cov,None,val))))
        model=select(candidates,name)
        predictions[name]=d["source_rna_mean"][test]+readout.predict(response(model,cov,None,test))
    if spatial is not None:
        candidates=[]
        for alpha in alphas:
            model=fit_sus(train,cov,spatial,alpha)
            candidates.append((model,d["source_rna_mean"][val]+readout.predict(response(model,cov,spatial,val))))
        model=select(candidates,"observed_spatial_cross_moment")
        predictions["observed_spatial_cross_moment"]=d["source_rna_mean"][test]+readout.predict(response(model,cov,spatial,test))
        rank_records["observed_spatial_cross_moment"]=model.rank_certificate_
    # True-target readout diagnostic is NEVER included in baseline success tests.
    predictions["oracle_true_target_delta_readout_diagnostic"] = d["source_rna_mean"][test]+readout.predict(dy[test])
    for arm, prediction in predictions.items():
        for position,index in enumerate(test):
            if arm=="seen_condition_training_mean_delta" and not np.isfinite(prediction[position]).all():
                continue
            if not np.isfinite(prediction[position]).all():
                raise FloatingPointError(f"Nonfinite prediction in {arm}")
            r=m["records"][int(index)]
            for policy in ("raw","project_nonnegative"):
                pred=prediction[position] if policy=="raw" else np.maximum(prediction[position],0)
                corr=None
                pred_delta=pred-d["source_rna_mean"][index]
                true_delta=drna[index]
                if np.std(pred_delta)>1e-12 and np.std(true_delta)>1e-12:
                    corr=float(np.corrcoef(pred_delta,true_delta)[0,1])
                rows.append({"arm":arm,"record_index":int(index),"unit_id":r["unit_id"],
                             "action_id":r["action_id"],"split":"test","support_policy":policy,
                             "mean_rmse":float(np.sqrt(np.mean((pred-y[index])**2))),
                             "delta_correlation":corr,
                             "raw_negative_fraction":float(np.mean(prediction[position]<0)),
                             "oracle":arm.startswith("oracle_")})
    with (out/"unit_scores.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={}
    availability={}
    for arm,pred in predictions.items():
        available=np.isfinite(pred).all(1)
        availability[arm]={"available_records":int(available.sum()),"total_records":len(test),
                           "comparison_requires_same_available_subset":not bool(available.all())}
        summary[arm]={policy:(macro_rmse(pred[available] if policy=="raw" else np.maximum(pred[available],0),y[test][available],units[test][available]) if available.any() else None)
                      for policy in ("raw","project_nonnegative")}
    result={"status":"experimental_pilot_completed_not_promoted","summary_mean_rmse":summary,
            "data_audit":archive.audit,"rank_certificates":rank_records,"selection":selections,
            "alpha_grid":list(alphas),"control_seed":int(seed),"kernel_status":kernel_status,"availability":availability,
            "environment":{"python":platform.python_version(),"numpy":np.__version__},
            "elapsed_seconds":time.perf_counter()-t0,**common,
            "not_completed":["independent-dataset replication","response-operator transfer experiment",
                             "full-chain readout selection sensitivity","raw cell distribution evaluation",
                             "causal identification","v5 source integration and historical regression"]}
    (out/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    np.savez_compressed(out/"predictions.npz",test_indices=test,**predictions)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True);parser.add_argument("--manifest",required=True)
    parser.add_argument("--out",required=True);parser.add_argument("--seed",type=int,default=71)
    parser.add_argument("--alphas",type=float,nargs="+",default=[.001,.1,10.0])
    args=parser.parse_args()
    result=run(EndpointArchive.load(args.archive,args.manifest),args.out,seed=args.seed,alphas=tuple(args.alphas))
    print(json.dumps({"status":result["status"],"summary_mean_rmse":result["summary_mean_rmse"]},indent=2))

if __name__=="__main__":main()
