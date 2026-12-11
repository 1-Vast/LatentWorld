"""Re-read biological targets; independently score the frozen prediction arrays."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def score(data, run):
    with np.load(data / "sctie.npz") as f:
        group = f["group"]
        y = f["x"][:, ::4].astype(float)
    means = {str(g):y[group == g].mean(0) for g in np.unique(group)}
    queries = [(0,1,"2-3","4-2"), (1,1,"4-2","6-1"), (1,1,"4-2","6-2"),
               (0,2,"2-3","6-1"),(0,2,"2-3","6-2")]
    accum = defaultdict(lambda:defaultdict(list))
    with np.load(run / "predictions.npz") as predictions:
        for k, value in predictions.items():
            assert value.shape == (2,3,64) and np.isfinite(value).all()
            method=k.split("-")[0]
            for i,h,s,t in queries:
                start, end = means[s], means[t]
                origin, pred = value[i,0], value[i,h]
                observed = end-start
                change = pred-origin
                norm = np.linalg.norm(change)
                true_norm = np.linalg.norm(observed)
                accum[method][s+">"+t].append(dict(
                    start_rmse=float(np.sqrt(np.mean((origin-start)**2))),
                    end_rmse=float(np.sqrt(np.mean((pred-end)**2))),
                    change_rmse=float(np.sqrt(np.mean((change-observed)**2))),
                    change_cosine=float(observed@change / (norm*true_norm)) if norm > 1e-8 else None,
                    change_norm_ratio=float(norm / true_norm)))
    results = {}
    for m, by in accum.items():
        results[m] = {}
        for q, rep in by.items():
            results[m][q] = {k:float(np.mean([r[k] for r in rep])) if rep[0][k] is not None else None
                                for k in rep[0]}
            results[m][q]["seed_end_rmse"] = [r["end_rmse"] for r in rep]
    with np.load(run / "clocks.npz") as z:
        times = {m:np.mean([z[k] for k in z if k.split("-")[0] == m],axis=0).tolist()
                 for m in sorted(set(k.split("-")[0] for k in z))}
    output = {"unit":"log normalized expression on 64 RNA genes excluded from both encoders",
              "mean_across_initializations_by_source_and_target":results,
              "mean_inferred_time_at_D2_3_and_D4_2":times}
    (run/"scores.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    for k,r in results.items():
        print(k, [round(r[s+">"+t]["end_rmse"],5) for _,_,s,t in queries])
    print(times)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    args=ap.parse_args()
    score(args.data,args.run)
