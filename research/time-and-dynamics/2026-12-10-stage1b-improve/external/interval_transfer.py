"""Evaluate pre-existing interval ridge checkpoints on a separate study."""
import json
import sys
from pathlib import Path

import numpy as np


def evaluate(datafile, interval_dir, output):
    meta = json.loads((interval_dir / "summary.json").read_text())
    forecast = np.load(interval_dir / "predictions.npz")
    weights = np.load(interval_dir / "weights.npz")
    genes, levels = forecast["genes"], forecast["levels"]
    with np.load(datafile) as a:
        assert (a["source_observed"][:, genes] & a["target_observed"][:, genes]).all()
        def states(side):
            return np.stack([np.quantile(x[m][:, genes], levels, axis=0).T.flatten()
                             for x, m in zip(a[side+"_x"], a[side+"_valid"])])
        x, y = states("source"), states("target")
        t, h = a["source_time_hours"]/24, a["elapsed_hours"]/24
        group = a["group_id"]
        pairs = []
        for g in np.unique(group):
            rows = np.flatnonzero(group == g)
            rows = rows[np.argsort(a["step_index"][rows])]
            assert np.all(a["target_id"][rows[:-1]] == a["source_id"][rows[1:]])
            pairs.extend(zip(rows[:-1],rows[1:]))
    i, j = np.array(pairs).T
    truth = y[j]
    outputs = {"truth":truth, "pairs":np.array(pairs), "groups":group[i], "genes":genes}
    report = {}
    def record(name, p):
        error = np.sqrt(((p-truth)**2).mean(1))
        by = {g:float(error[group[i]==g].mean()) for g in np.unique(group[i])}
        report[name] = {"rmse":float(np.mean(list(by.values()))), "groups":by}
        outputs[name] = p
    record("persistence",x[i])
    for fit in ("single","joint"):
        for path in ("direct","open"):
            alpha = meta[f"Cuomo/{fit}/{path}"]["alpha"]
            prefix = f"Cuomo_{fit}_{path}_test_{alpha}"
            mean, scale, coef = [weights[prefix+"_"+k] for k in ("mean","scale","coef")]
            def step(z, at, dt):
                f = np.c_[np.ones(len(z)),np.log1p(at),np.log1p(dt),(z-mean)/scale/np.sqrt(z.shape[1])]
                return np.sort((z+f@coef).reshape(-1,len(genes),len(levels)),axis=2).reshape(z.shape)
            if path == "direct":
                record(f"{fit}/{path}", step(x[i],t[i],h[i]+h[j]))
            else:
                mid = step(x[i],t[i],h[i])
                record(f"{fit}/{path}",step(mid,t[j],h[j]))
                record(f"{fit}/measured",step(x[j],t[j],h[j]))
                others = np.array([np.flatnonzero((t[i]==t[row]) & (group[i]!=group[row])) for row in i])
                assert others.shape == (len(i),1)
                delta = (mid-x[i])[others[:,0]]
                record(f"{fit}/swap",step(x[i]+delta,t[j],h[j]))
    np.savez_compressed(output / "ridge_external_predictions.npz", **outputs)
    (output / "ridge_external_summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    evaluate(*(Path(arg) for arg in sys.argv[1:]))
