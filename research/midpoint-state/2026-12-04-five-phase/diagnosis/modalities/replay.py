"""Fixed paired field, missing ATAC at deployment, same donors and RNA endpoints."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

OLD=Path("/root/autodl-tmp/lcw_etg20_20261203/multiome")
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(OLD))
import compare as previous


def frozen_weights(x,a,train,days):
    active=np.argsort(-x[train].mean((0,1,2)),kind="stable")[:1024]
    selected=active[np.argsort(-x[train][:,:,:,active].var((0,1,2)),kind="stable")[:64]]
    regions=np.argsort(-a[train].var((0,1,2)),kind="stable")[:64]
    r=previous.coordinates(x[:,:,:,selected].astype(float),train)
    c=previous.coordinates(a[:,:,:,regions].astype(float),train)
    z=np.concatenate([r["score"],c["score"]],axis=2)
    weights={"genes_idx":selected,"regions":regions,"joint":previous.field(z,train,days),
             "rna_field":previous.field(z[:,:,:2],train,days),
             "proxy":previous.fit(z[train,:,:2].reshape(-1,2),z[train,:,2:].reshape(-1,2))}
    for tag,v in (("rna",r),("atac",c)):
        for key in ("ref","axis","scale"):
            weights[tag+"_"+key]=v[key]
    return weights


def forecast(w,rna,atac,days,start,end,mode):
    residual=rna-w["rna_ref"][start]
    z=residual@w["rna_axis"]/w["rna_scale"]
    extra=residual-(z*w["rna_scale"])@w["rna_axis"].T
    if mode=="carry":return w["rna_ref"][end]+residual
    if mode=="rna":
        v=z
        matrix=w["rna_field"]
    else:
        if mode=="proxy":
            az=z@w["proxy"]
        elif atac is None:
            az=np.zeros(w["atac_axis"].shape[1])
        else:
            az=(atac-w["atac_ref"][start])@w["atac_axis"]/w["atac_scale"]
        v=np.r_[z,az]
        matrix=w["joint"]
    for dt in np.diff(days[start:end+1]):
        v=v+dt*v@matrix
    return w["rna_ref"][end]+extra+(v[:2]*w["rna_scale"])@w["rna_axis"].T


def evaluate_panel(label):
    if label=="four": donors,days=previous.DONORS,previous.DAYS[[0,1,3,4]]
    else: donors,days=(13176,31800,32606),previous.DAYS
    x,a,genes,manifest=previous.load_panel(OLD,donors,days)
    old_manifest=json.loads((OLD/label/"manifest.json").read_text())
    assert manifest==old_manifest
    archive=np.load(OLD/label/"predictions.npz")
    path=HERE/label
    path.mkdir(exist_ok=True)
    rows=[]; arrays={}
    historical_max=0.;new_missing_max=0.;separate_zero_max=0.;checks=0
    for u,donor in enumerate(donors):
        train=np.array([j for j in range(len(donors)) if j!=u])
        weight_path=path/f"weights_{donor}.npz"
        np.savez(weight_path,**frozen_weights(x,a,train,days))
        with np.load(weight_path) as w:
            xr=x[u][:,:,w["genes_idx"]].astype(float).mean(1)
            ar=a[:,:,:,w["regions"]].astype(float).mean(2)
            np.testing.assert_array_equal(genes[w["genes_idx"]],archive[f"d{u}_genes"])
            for start,end in itertools.combinations(range(len(days)),2):
                if end-start>2:continue
                tag=f"d{u}_{start}_{end}_"
                scores={}
                origin=xr[start]
                pred={"own":forecast(w,origin,ar[u,start],days,start,end,"joint"),
                      "missing":forecast(w,origin,None,days,start,end,"joint"),
                      "proxy":forecast(w,origin,None,days,start,end,"proxy"),
                      "rna":forecast(w,origin,None,days,start,end,"rna"),
                      "carry":forecast(w,origin,None,days,start,end,"carry"),
                      "direct_rna":archive[tag+"direct_rna"]}
                for j in train:pred[f"swapped{j}"]=forecast(w,origin,ar[j,start],days,start,end,"joint")
                alias={"own":"joint","proxy":"proxy","rna":"independent","carry":"carry"}
                alias.update({f"swapped{j}":f"swapped{j}" for j in train})
                for k,v in alias.items():
                    historical_max=max(historical_max,float(np.max(abs(archive[tag+v]-pred[k]))))
                    checks+=1
                # Linear field permits a wholly independent missing-column reference from legacy predictions.
                recovered=np.mean([archive[tag+f"swapped{j}"] for j in train],axis=0)
                new_missing_max=max(new_missing_max,float(max(abs(recovered-pred["missing"]))))
                mat=np.eye(4)
                for h in np.diff(days[start:end+1]):mat=mat@(np.eye(4)+h*w["joint"])
                rz=(origin-w["rna_ref"][start])@w["rna_axis"]/w["rna_scale"]
                indep=w["rna_ref"][end]+origin-w["rna_ref"][start]
                indep=indep+((np.r_[rz,np.zeros(2)]@mat)[:2]*w["rna_scale"]-rz*w["rna_scale"])@w["rna_axis"].T
                separate_zero_max=max(separate_zero_max,float(max(abs(indep-pred["missing"]))))
                np.testing.assert_allclose(archive[tag+"truth"],xr[end],atol=1e-12,rtol=0)
                arrays[tag+"truth"]=xr[end]
                for k,v in pred.items():
                    arrays[tag+k]=v
                    scores[k]=float(np.linalg.norm(v-xr[end])/np.sqrt(len(v)))
                scores["swap"]=float(np.mean([scores.pop(f"swapped{j}") for j in train]))
                rows.append(dict(donor=donor,start=int(days[start]),end=int(days[end]),
                                 steps=end-start,scores=scores))
    np.savez_compressed(path/"all_predictions.npz",**arrays)
    modes=rows[0]["scores"]
    summary={}
    donor_scores={}
    for h in (1,2):
        groups={d:[r for r in rows if r["donor"]==d and r["steps"]==h] for d in donors}
        per={d:{m:float(np.mean([r["scores"][m] for r in g])) for m in modes} for d,g in groups.items()}
        donor_scores[h]=per
        summary[h]={m:float(np.mean([v[m] for v in per.values()])) for m in modes}
    assert max(historical_max,new_missing_max,separate_zero_max)<1e-10
    return dict(summary=summary,donors=donor_scores,n_windows={h:sum(r["steps"]==h for r in rows) for h in (1,2)},
                n_donors=len(donors),n_samples=len(manifest),n_nuclei=96*len(manifest),
                matched_archived_predictions=checks,max_historical_error=historical_max,
                independent_missing_from_other_donors=new_missing_max,
                independent_missing_explicit_matrix_product=separate_zero_max,
                archived_sha256=hashlib.sha256((OLD/label/"predictions.npz").read_bytes()).hexdigest())


if __name__=="__main__":
    results={k:evaluate_panel(k) for k in ("four","five_days")}
    (HERE/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print({k:v["summary"] for k,v in results.items()})
