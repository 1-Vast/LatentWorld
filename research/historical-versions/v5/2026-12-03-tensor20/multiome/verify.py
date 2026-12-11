"""Rebuild empirical endpoints and evaluate saved predictions, without fitting a model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def verify_panel(folder, data, rerun):
    archive = json.loads((folder / "manifest.json").read_text())
    for sample in archive:
        path = data / f"{sample['donor']}-{sample['day']}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sample["sha256"]
    scores = json.loads((folder / "scores.json").read_text())
    days = sorted({s["day"] for s in archive})
    donors = sorted({s["donor"] for s in archive})
    checked = 0
    max_score = max_truth = max_platform = max_probability = 0.0
    donor_means = {}
    with np.load(folder / "predictions.npz") as pred, np.load(rerun / "predictions.npz") as local:
        assert set(local.files) == set(pred.files)
        for k in pred.files:
            if pred[k].dtype.kind == "U":
                assert np.array_equal(pred[k],local[k])
            else:
                max_platform = max(max_platform, float(np.max(np.abs(local[k]-pred[k]))))
        for row in scores["rows"]:
            donor, start, end = (row[k] for k in ("donor", "start", "end"))
            idx = donors.index(donor)
            prefix = f"d{idx}_{days.index(start)}_{days.index(end)}_"
            with np.load(data / f"{donor}-{end}.npz") as raw:
                mapping = {v:i for i,v in enumerate(raw["genes"])}
                selected = [mapping[g] for g in pred[f"d{idx}_genes"]]
                observed = raw["x"][:,selected].astype(np.float64).mean(0)
            max_truth = max(max_truth, float(np.abs(observed-pred[prefix+"truth"]).max()))
            probs = pred[prefix+"phase_probability"]
            assert len(probs)==row["n_start_candidates"] and np.min(probs)>=0
            max_probability = max(max_probability, abs(float(probs.sum())-1))
            for model, expected in row["scores"].items():
                keys = [prefix+model] if model!="swapped" else [prefix+f"swapped{j}" for j in range(len(donors)) if j!=idx]
                observed_rmse = np.mean([np.linalg.norm(pred[k]-observed)/np.sqrt(len(observed)) for k in keys])
                max_score = max(max_score, abs(float(observed_rmse)-expected))
                checked += 1
        for donor in donors:
            rows = [r for r in scores["rows"] if r["donor"]==donor and r["steps"]>1]
            donor_means[donor] = {m:float(np.mean([r["scores"][m] for r in rows])) for m in rows[0]["scores"]}
        for label, summary in scores["summary"].items():
            rows = [r for r in scores["rows"] if label=="all" or (label=="one" and r["steps"]==1) or (label=="multi" and r["steps"]>1) or (label=="ambiguous" and r["n_start_candidates"]>1)]
            for model, expected in summary.items():
                max_score = max(max_score, abs(np.mean([r["scores"][model] for r in rows])-expected))
        assert max(max_truth,max_score,max_probability,max_platform)<1e-9
        return dict(slices=len(archive),windows=len(scores["rows"]),checked_scores=checked,
                    compared_arrays=len(pred.files),max_reconstructed_target_difference=max_truth,
                    max_score_difference=max_score,max_platform_difference=max_platform,
                    max_phase_probability_sum_error=max_probability,multistep_by_donor=donor_means)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("reruns",type=Path,help="parent of local-four and local-five_days")
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    receipt={p:verify_panel(here/p,args.data,args.reruns/("local-"+p)) for p in ("four","five_days")}
    (here/"verification.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print({p:{k:v for k,v in r.items() if k!="multistep_by_donor"} for p,r in receipt.items()})
