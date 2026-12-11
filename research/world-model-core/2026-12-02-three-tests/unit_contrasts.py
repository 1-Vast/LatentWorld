"""Collapse repeated horizons within donor before describing paired forecast improvements."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def compare(a,b):
    # Positive values mean the candidate (a) has lower RMSE than the reference (b).
    improvement=np.asarray(b)-np.asarray(a)
    omissions=[float(np.delete(improvement,i).mean()) for i in range(len(improvement))]
    return dict(n=len(a),mean_reduction=float(improvement.mean()),better=int((improvement>0).sum()),
                per_unit=improvement.tolist(),leave_one_mean_range=[min(omissions),max(omissions)])


def main():
    h=json.loads((ROOT/"multiome-test.json").read_bytes())
    arms=("mean","composition","atac","stage","persist","wrong")
    scores={}
    for arm in arms:
        by_horizon=[[np.mean([d[f"wrong{k}"] for k in (1,2,3)]) if arm=="wrong" else d[arm]
                     for d in v["loo"]] for v in h.values()]
        scores[arm]=np.mean(by_horizon,axis=0)
    clones=json.loads((ROOT/"clones.json").read_bytes())["results"]["paired"]
    out=dict(atac_vs_composition=compare(scores["atac"],scores["composition"]),
             composition_vs_mean=compare(scores["composition"],scores["mean"]),
             atac_vs_swapped=compare(scores["atac"],scores["wrong"]),
             atac_vs_stage=compare(scores["atac"],scores["stage"]),
             clone_open_vs_direct=compare(clones["open"]["delta"],clones["direct_paired_contrast"]["delta"]),
             clone_direct_vs_zero=compare(clones["direct_paired_contrast"]["delta"],clones["zero"]["delta"]))
    (ROOT/"unit-contrasts.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out))


if __name__=="__main__":main()
