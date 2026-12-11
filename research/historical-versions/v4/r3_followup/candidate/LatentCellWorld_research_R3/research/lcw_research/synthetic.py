"""Falsification-oriented synthetic experiments, NOT biological validation.

Includes a self-consistency positive case, an action-only null, constant
covariance nonidentifiability, and an invariance-violation negative case.
Independent endpoint cells are sampled; no cell pairing is provided to a model.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
from lcw_mechanism.world.state import population_moments
from .susceptibility import SharedSusceptibility, altered_reference
from .baselines import ContrastRidge, ContrastKernelRidge, contrast_features
from .archive import write_archive


def generate(seed, case="shared_response", *, n_train=64, n_validation=20, n_test=28, cells=128, k=4, a=2):
    if case not in {"shared_response","action_only_null","constant_covariance","changed_test_mechanism"}:
        raise ValueError("Unknown synthetic case")
    rng=np.random.default_rng(seed)
    n=n_train+n_validation+n_test
    h=rng.normal(0,0.22,(k,a));g=rng.normal(0,0.12,(k,a))
    if case=="action_only_null":h[:]=0
    actions=rng.uniform(-1,1,(n,a))
    means=[];covariances=[];targets=[];oracle_targets=[]
    for i in range(n):
        mu=rng.normal(0,0.35,k)
        factor=rng.normal(size=(k,k))
        sig=factor@factor.T/k+0.2*np.eye(k)
        if case=="constant_covariance":sig=np.eye(k)
        source=rng.multivariate_normal(mu,sig,size=cells)
        observed=population_moments(source)
        # Constant covariance case deliberately supplies the known same Sigma;
        # other cases condition on the observed source state. Both are labeled.
        source_cov=sig if case=="constant_covariance" else observed.covariance
        current_h=-h if case=="changed_test_mechanism" and i>=n_train+n_validation else h
        endpoint_mean=observed.mean+g@actions[i]+source_cov@current_h@actions[i]
        independent_endpoint=rng.multivariate_normal(endpoint_mean,sig,size=cells)
        means.append(observed.mean);covariances.append(source_cov)
        targets.append(independent_endpoint.mean(0));oracle_targets.append(endpoint_mean)
    splits=["train"]*n_train+["validation"]*n_validation+["test"]*n_test
    return {"source_mean":np.asarray(means),"source_covariance":np.asarray(covariances),
            "target_mean":np.asarray(targets),"oracle_target_mean":np.asarray(oracle_targets),
            "action":actions,"reference_action":np.zeros_like(actions),
            "true_h":h,"true_g":g,"splits":splits,"case":case,"seed":seed}


def benchmark(out, *, seeds=(7,17,29)):
    out=Path(out)
    if out.exists():raise FileExistsError("Use a new output folder")
    out.mkdir(parents=True)
    start=time.perf_counter();rows=[];certs={};recovery=[]
    for seed in seeds:
        for case in ("shared_response","action_only_null","constant_covariance","changed_test_mechanism"):
            d=generate(seed,case)
            idx={s:np.flatnonzero(np.asarray(d["splits"])==s) for s in ("train","validation","test")}
            tr,va,te=idx["train"],idx["validation"],idx["test"]
            cov,mu,q=d["source_covariance"],d["source_mean"],d["action"]
            delta=d["target_mean"]-mu
            def fit(covs,alpha,mode="refit",ref=None):
                return SharedSusceptibility(alpha=alpha,coordinate_id="synthetic.fixed.v1",action_schema_id="synthetic.descriptor.v1").fit(
                    covs[tr],q[tr],delta[tr],training_units=[f"synthetic_{i}" for i in tr],mode=mode,reference=ref)
            def choose(candidates):
                return min(candidates,key=lambda item:np.mean((item[1]-delta[va])**2))[0]
            models={};predictions={}
            pooled=np.repeat(cov[tr].mean(0)[None],len(cov),axis=0)
            diagonal=np.asarray([np.diag(np.diag(s)) for s in cov])
            for name,covs in (("full",cov),("diagonal",diagonal),("pooled",pooled)):
                candidates=[]
                for alpha in (0.0001,0.01,1.0):
                    model=fit(covs,alpha);candidates.append((model,model.predict(covs[va],q[va])))
                model=choose(candidates);models[name]=model
                predictions[name]=mu[te]+model.predict(covs[te],q[te])
                certs[f"{case}/{seed}/{name}"]=model.rank_certificate_
            for name,mode,reference in (("zero_refit","zero",None),
                 ("permuted_frozen_refit","frozen",altered_reference(models["full"].export_reference(),"permuted",seed=seed)),
                 ("random_frozen_refit","frozen",altered_reference(models["full"].export_reference(),"random_frozen",seed=seed))):
                model=choose([(mo,mo.predict(cov[va],q[va])) for mo in [fit(cov,alpha,mode,reference) for alpha in (0.0001,0.01,1.0)]])
                predictions[name]=mu[te]+model.predict(cov[te],q[te])
            predictions["persistence"]=mu[te]
            predictions["global_training_mean_delta_weak"]=mu[te]+delta[tr].mean(0)
            for name,f in (("mean_action_ridge",contrast_features(mu,q)),
                           ("moment_action_ridge",contrast_features(mu,q,covariances=cov))):
                model=choose([(mo,mo.predict(f[va])) for mo in [ContrastRidge(alpha).fit(f[tr],delta[tr]) for alpha in (0.0001,0.01,1.0)]])
                predictions[name]=mu[te]+model.predict(f[te])
            tri=np.triu_indices(mu.shape[1]);s=np.column_stack([mu,cov[:,tri[0],tri[1]]])
            model=choose([(mo,mo.predict(s[va],q[va])) for mo in [ContrastKernelRidge(alpha).fit(s[tr],q[tr],delta[tr]) for alpha in (0.0001,0.01,1.0)]])
            predictions["moment_contrast_krr"]=mu[te]+model.predict(s[te],q[te])
            # Deliberately break ONLY the shared operator at inference; preserve G.
            comp=models["full"].predict_components(cov[te],q[te])
            predictions["zero_at_inference"]=mu[te]+comp["action_main_effect"]
            for name,pred in predictions.items():
                for r,i in enumerate(te):
                    rows.append({"case":case,"seed":int(seed),"unit_id":f"synthetic_{i}","arm":name,
                                 "observed_endpoint_rmse":float(np.sqrt(np.mean((pred[r]-d["target_mean"][i])**2))),
                                 "known_mean_rmse":float(np.sqrt(np.mean((pred[r]-d["oracle_target_mean"][i])**2)))})
            recovery.append({"case":case,"seed":int(seed),
                             "h_error":float(np.linalg.norm(models["full"].self_operator_-d["true_h"])),
                             "identifiable_after_action":models["full"].rank_certificate_["full_column_rank_after_nuisance"]})
    with (out/"unit_scores.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for case in sorted({r["case"] for r in rows}):
        for arm in sorted({r["arm"] for r in rows}):
            values=[r["observed_endpoint_rmse"] for r in rows if r["case"]==case and r["arm"]==arm]
            summary.append({"case":case,"arm":arm,"macro_rmse":float(np.mean(values))})
    receipt={"kind":"synthetic_self_consistency_and_falsification_only","biological_mechanism_validated":False,
             "seeds":list(seeds),"summary":summary,"operator_recovery":recovery,
             "rank_certificates":certs,"seconds":time.perf_counter()-start,
             "environment":{"python":platform.python_version(),"numpy":np.__version__},
             "interpretation":["Positive case uses this model family as generator and does not establish real-world novelty.",
                               "Constant covariance makes the mechanism confounded with an action-only map.",
                               "Changed-test-mechanism case violates sharing, so data rank alone cannot ensure transfer.",
                               "Each seed generates a new synthetic dataset; these are not biological replicates."]}
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding="utf-8")
    return receipt


def make_smoke_archive(out, seed=7):
    out=Path(out)
    d=generate(seed,n_train=24,n_validation=8,n_test=12,cells=32,k=3,a=2)
    rng=np.random.default_rng(seed+101)
    read=rng.normal(0,0.15,(3,8))
    # Positive synthetic expression means; these are not real log-count cells.
    srna=3+d["source_mean"]@read
    trna=srna+(d["target_mean"]-d["source_mean"])@read
    arrays={name:d[name] for name in ("source_mean","source_covariance","target_mean","action","reference_action")}
    arrays.update(source_rna_mean=srna,target_rna_mean=trna)
    manifest={"schema":"lcw.unpaired.summary.v1","data_kind":"synthetic_smoke_only",
              "reference_semantics":"contemporaneous_control","coordinate_id":"synthetic.fixed.v1",
              "action_schema_id":"synthetic.descriptor.v1","training_transform_sha256":hashlib.sha256(b"identity synthetic transform v1").hexdigest(),
              "feature_mask_sha256":hashlib.sha256(b"all three fixed synthetic coordinates measured").hexdigest(),
              "program_or_feature_provenance":"synthetic fixed coordinates; not biological programs",
              "coordinate_features":[f"m{i}" for i in range(3)],"expression_genes":[f"synthetic_g{i}" for i in range(8)],
              "indivisible_relations":["unit_id",["source_sample_id","target_sample_id","control_id"]],
              "records":[{"unit_id":f"u{i}","source_sample_id":f"s{i}","target_sample_id":f"t{i}","control_id":f"s{i}",
                          "action_id":f"synthetic_action_{i}","split":split} for i,split in enumerate(d["splits"])]}
    write_archive(out/"smoke.npz",out/"smoke.json",arrays,manifest)
    return out/"smoke.npz",out/"smoke.json"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True);parser.add_argument("--make-smoke-archive",action="store_true")
    args=parser.parse_args()
    if args.make_smoke_archive:print(tuple(map(str,make_smoke_archive(args.out))))
    else:
        receipt=benchmark(args.out)
        print(json.dumps({"kind":receipt["kind"],"seconds":receipt["seconds"],"summary":receipt["summary"]},indent=2))

if __name__=="__main__":main()
