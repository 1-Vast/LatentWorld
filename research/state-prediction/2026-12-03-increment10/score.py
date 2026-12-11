"""Recompute held-query metrics using actual future profiles and independent culture units."""
import argparse
import json
from pathlib import Path
import numpy as np

ROUTES = ("open","sham","same_direct","direct","ridge","oracle","parent","parent_direct","gate")

def cluster_contrasts(records):
    names=sorted(records)
    components=[]
    for name in names:
        same=[x for x in components if any(set(records[g]["donors"]) & set(records[name]["donors"]) for g in x)]
        components=[x for x in components if x not in same]+[[name]+[v for part in same for v in part]]
    draws=np.random.default_rng(1203).integers(0,len(components),(10000,len(components)))
    size=np.array(list(map(len,components)))
    out={}
    for left in ("open","gate"):
        for right in ("sham","same_direct","ridge","direct","parent","open"):
            if left==right:continue
            values={g:records[g]["rmse"][left]-records[g]["rmse"][right] for g in names}
            sums=np.array([sum(values[g] for g in c) for c in components])
            sim=sums[draws].sum(1)/size[draws].sum(1)
            out[f"{left}-{right}"]=dict(difference=float(np.mean(list(values.values()))),
                  wins=sum(x < -1e-12 for x in values.values()),ties=sum(abs(x)<=1e-12 for x in values.values()),
                  ci95=np.quantile(sim,[.025,.975]).tolist() if len(components)>1 else None)
    return components,out

def root_mse(pred,target):
    return np.sqrt(np.mean((pred-target)**2,axis=-1))

def one(q,gate,idx):
    g=idx
    if not g.any():return None
    scores={k:float(root_mse(gate["prediction"][g] if k=="gate" else q[k][g],q["y"][g]).mean()) for k in ROUTES}
    rec=dict(n=int(g.sum()),rmse=scores,donors=sorted(set(q["donors"][g])),rank=int(len(gate["keep"])),
             accepted_axes=int(sum(gate["keep"])),timing_accuracy=float((q["p"][g].argmax(1)==q["stage"][g]).mean()))
    # Score individual wrong-origin transmissions; averaging their predictions before RMSE changes the question.
    receivers,sources=q["swap_receiver"],q["swap_source"]
    same=g[receivers].copy()
    if "origin_plate_ids" in q:
        for k in ("origin_plate_ids","mid_plate_ids"):
            same&=(q[k][receivers]==q[k][sources]).all(1)
    if same.any():
        i=receivers[same];y=q["y"][i]
        wrong=root_mse(q["swap_each"][same],y); own=root_mse(q["open"][i],y)
        rec["same_minus_wrong48"]=float(np.mean([np.mean((own-wrong)[i==j]) for j in np.unique(i)]))
        rec["wrong_pairs"]=int(len(i))
    plate=q["origin_plates"][g];delta=np.stack([q["delta_b"][g],q["delta_a"][g]],axis=1)
    true=delta-q["plate_drift24"][g]
    predicted=q["plate_extra24"][g]
    ok=np.isfinite(true).all(2)&np.isfinite(predicted).all(2)
    rec["crossplate_mse_gain24"]=float((true[ok]**2-(true[ok]-predicted[ok])**2).mean()) if ok.any() else None
    return rec

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",type=Path);ap.add_argument("out",type=Path);args=ap.parse_args()
    report={}
    for study in sorted(p for p in args.runs.iterdir() if p.is_dir()):
        sets={}
        for path in sorted(study.glob("*/test.npz")):
            with np.load(path) as q,np.load(path.parent/"gate.npz") as gate:
                masks={"all":np.ones(len(q["y"]),bool)}
                if study.name=="cuomo":masks.update(D0=q["stage"]==0,D1=q["stage"]==1)
                for name,idx in masks.items():
                    if idx.any():sets.setdefault(name,{})[path.parent.name]=one(q,gate,idx)
        res={}
        for name,records in sets.items():
            components,delta=cluster_contrasts(records)
            means={k:float(np.mean([v["rmse"][k] for v in records.values()])) for k in ROUTES}
            change=np.array([v["crossplate_mse_gain24"] for v in records.values() if v["crossplate_mse_gain24"] is not None])
            wrong=[v["same_minus_wrong48"] for v in records.values() if "same_minus_wrong48" in v]
            res[name]=dict(groups=records,n_windows=sum(x["n"] for x in records.values()),rmse=means,
                contrasts=delta,donor_overlap_components=components,mean_crossplate_mse_gain24=float(change.mean()) if len(change) else None,
                groups_improved_crossplate24=int(sum(change>0)),mean_same_minus_wrong48=float(np.mean(wrong)) if wrong else None,
                groups_better_same48=sum(x<0 for x in wrong),total_accepted_axes=sum(v["accepted_axes"] for v in records.values()),
                total_axes=sum(v["rank"] for v in records.values()))
        report[study.name]=res
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
