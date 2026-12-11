"""Independently score group-mean forecasts and inspect frozen operators."""
import hashlib
import json
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
s=json.loads((root/"scores.json").read_text())
assert hashlib.sha256((root/"fly.npz").read_bytes()).hexdigest()==s["input_sha256"]
for manifest in ["sources.json","late_sources.json"]:
    if (root/manifest).exists():
        for obj in json.loads((root/manifest).read_text()):
            raw=(root/"ranges"/obj["file"]).read_bytes()
            assert len(raw)==obj["bytes"] and hashlib.sha256(raw).hexdigest()==obj["sha256"]
with np.load(root/"fly.npz") as data,np.load(root/"predictions.npz") as archive:
    truth=np.stack([[data["x"][(data["lib"]==name)&(data["age"]==data["ages"][stop])].mean(0)
                     for _,stop in s["paths"]] for name in s["groups"]])
    assert np.array_equal(truth,archive["truth"])
    differences=[]; operators=[]
    for row in s["scores"]:
        value=archive["pred_{}_{}".format(row["seed"],row["arm"])]
        err=np.linalg.norm(value-truth,axis=-1)/np.sqrt(truth.shape[-1])
        differences.append(abs(err-row["rmse"]).max())
    for k in archive.files:
        if k.startswith("op_") and not k.endswith("_free"):
            p=archive[k]
            assert np.min(p)>=0 and np.allclose(p.sum(1),1)
            operators.append(float(abs(p.sum(1)-1).max()))
    assert max(differences)<1e-12
    rec={"forecast_scores":int(len(differences)*truth.shape[0]*truth.shape[1]),
         "maximum_forecast_rmse_difference":float(max(differences)),"valid_constrained_operators":len(operators),
         "max_mass_error":max(operators)}
with np.load(root/"operators.npz") as lp:
    diff=[]; fit=[]
    for row in json.loads((root/"operator_bounds.json").read_text()):
        key="{seed}_{arm}_{group}".format(**row)
        low,high,q,h,reference=[lp[key+"_"+v] for v in ["lo","hi","q","h","original"]]
        for obj in [low,high]:
            assert obj.min()>-1e-8 and np.max(abs(obj.sum(1)-1))<1e-7
            fit.append(abs(h@(obj-reference)).max())
        width=(q@(high-low))[row["component"]]
        diff.append(abs(width-row["width"]))
    assert max(diff)<1e-8 and max(fit)<1e-7
    rec.update(operator_bounds=len(diff),max_width_difference=float(max(diff)),max_training_operator_effect=float(max(fit)))
with np.load(root/"fly.npz") as d,np.load(root/"late.npz") as late:
    assert np.array_equal(d["genes"],late["genes"])
    x,lib,age=d["x"],d["lib"],d["age"]
    train=np.vstack([x[(lib=="exp1")&(age==j)][:93] for j in d["ages"][:3]])
    chrom=np.diff(late["a"].mean(axis=1),axis=0)[0]/np.maximum(.05,d["a"].std((0,1)))
    delta=[]
    for g,row in json.loads((root/"late_scores.json").read_text()).items():
        rna=np.diff(np.vstack([x[(lib==g)&(age==j)].mean(0) for j in d["ages"][2:]]),axis=0)[0]
        rna/=np.maximum(.05,train.std(0))
        value=np.sum((rna/np.linalg.norm(rna))*(chrom/np.linalg.norm(chrom)))
        delta.append(abs(value-row["cosine"]))
    assert max(delta)<1e-12
    rec["late_direction_max_difference"]=float(max(delta))
print(json.dumps(rec,indent=2))
