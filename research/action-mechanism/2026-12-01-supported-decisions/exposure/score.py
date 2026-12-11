"""Score a recorded 24-hour continuing-exposure measurement against the other 72-hour repeat."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rms(arr):
    return np.sqrt(np.mean(arr**2, axis=-1))


def prepare(path):
    with np.load(path, allow_pickle=False) as f:
        lab, mean, counts = f["labels"], f["mean"], f["count"]
    observed = {}
    for t, rep, plate in np.unique(lab[:, :3], axis=0):
        match = (lab[:, :3] == [t, rep, plate]).all(1)
        ctr = match & (np.char.lower(lab[:, 4]) == "control")
        if not ctr.any():
            raise ValueError("Missing contemporaneous reference")
        ref = np.average(mean[ctr], axis=0, weights=counts[ctr])
        for i in np.flatnonzero(match & ~ctr):
            key = (t, rep, lab[i, 4], float(lab[i, 5]))
            if key in observed:
                raise ValueError("Nonunique condition/replicate")
            observed[key] = (mean[i]-ref, plate, counts[i])
    return observed


def summarize(truth, prediction, plate, doses):
    result = []
    for group in sorted(set(plate)):
        use = (plate == group)
        y, yhat = rms(truth[use]), prediction[use]
        left, right = np.triu_indices(len(y), 1)
        dif, real = yhat[left]-yhat[right], y[left]-y[right]
        acc = np.where((abs(dif) <= 1e-10) | (abs(real) <= 1e-10), .5, (dif*real > 0).astype(float))
        match = doses[use][left] == doses[use][right]
        winners = (yhat <= min(yhat)+1e-10)
        result.append(dict(plate=group, n=int(use.sum()), pairs=len(left), matched_pairs=int(match.sum()),
                           regret=float(y[winners].mean()-y.min()), concordance=float(acc.mean()),
                           within_dose=float(acc[match].mean()), scalar_mae=float(np.abs(y-yhat).mean())))
    return result


def run():
    data = prepare(HERE/"wells.npz")
    keys = sorted({(treatment, dose) for _, _, treatment, dose in data})
    times, reps = ("24.0", "72.0"), ("rep1", "rep2")
    keys = [k for k in keys if all((t,r,*k) in data for t in times for r in reps)]
    doses = np.array([k[1] for k in keys])
    folds = []
    for i, rep in enumerate(reps):
        other = reps[1-i]
        early = np.stack([data[times[0],other,*k][0] for k in keys])
        late = np.stack([data[times[1],rep,*k][0] for k in keys])
        plate = np.array([data[times[1],rep,*k][1] for k in keys])
        cost = rms(early)
        dose_vec = np.stack([early[doses == d].mean(axis=0) for d in doses])
        dose_cost = np.array([cost[doses == d].mean() for d in doses])
        vectors = {"zero": np.zeros_like(early), "pooled_24": np.broadcast_to(early.mean(0), early.shape),
                   "dose_vector_24": dose_vec, "condition_vector_24": early}
        arms = {k: rms(value) for k,value in vectors.items()}
        arms["dose_cost_24"] = dose_cost
        for arm, forecast in arms.items():
            rows = summarize(late, forecast, plate, doses)
            for row in rows:
                row.update(arm=arm, target_repeat=rep, source_repeat=other)
                if arm in vectors:
                    selected = (plate == row["plate"])
                    row["vector_rmse"] = float(rms(vectors[arm][selected]-late[selected]).mean())
                folds.append(row)
    macro = {}
    for arm in sorted({r["arm"] for r in folds}):
        rr = [r for r in folds if r["arm"] == arm]
        macro[arm] = {m: float(np.mean([r[m] for r in rr])) for m in
                      ("regret", "concordance", "within_dose", "scalar_mae", "vector_rmse") if m in rr[0]}
    return {"conditions": len(keys), "distinct_drugs": len(set(k[0] for k in keys)), "folds": folds, "macro": macro}


if __name__ == "__main__":
    res = run()
    res["archive_sha256"] = hashlib.sha256((HERE/"wells.npz").read_bytes()).hexdigest()
    (HERE/"first.json").write_text(json.dumps(res, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(res["macro"], indent=2))
