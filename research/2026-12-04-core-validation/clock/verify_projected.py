"""Recompute held-out targets, projected forecasts and all orientation scores."""
import json
from pathlib import Path

import numpy as np

from projected import inputs


def audit(study):
    base = Path("projected") / study
    summary = json.loads((base / "summary.json").read_text())
    x, subjects, _, splits = inputs(study)
    scores, largest_error, worst_projection, count = {}, 0., 0., 0
    for i, (train, test, _) in enumerate(splits):
        params = summary["fits"][str(i)]
        f = np.load(base / f"fold{i}-projected.npz")
        sel = np.load(base / f"fold{i}-input.npz")
        assert np.array_equal(train, sel["train"]) and np.array_equal(test, sel["test"])
        assert set(subjects[train]).isdisjoint(subjects[test])
        q = x[test][:, :, sel["genes"]].astype(float)
        n, t, g = q.shape
        y = np.stack([q[:, h:t-2+h].reshape(-1, g) for h in (1, 2)], axis=1)
        assert np.array_equal(y, f["truth"])
        assert np.array_equal(f["groups"], np.repeat(subjects[test], t - 2))
        c = f["candidate_predictions"].transpose(0, 2, 1, 3)
        z = c - c.mean(axis=2, keepdims=True)
        d = f["direct"]
        residual = f["world"] - d
        part = np.empty_like(d)
        for j in range(len(d)):
            for h in range(2):
                design = z[j, h].T
                beta = np.linalg.lstsq(design, residual[j, h], rcond=1.e-6)[0]
                part[j, h] = design @ beta
        weights = np.asarray(params["coeff"])
        reconstructed = d + weights[:, 0, None]*part + weights[:, 1, None]*(residual-part)
        worst_projection = max(worst_projection, np.abs(reconstructed-f["projected"]).max())
        names = list(summary["scores"]) + [f"shuffle{j}" for j in range(32)]
        for group in np.unique(f["groups"]):
            mask = f["groups"] == group
            scores[str(group)] = {}
            for k in names:
                pred = f[k][mask] if k != "projected" else reconstructed[mask]
                value = np.linalg.norm(y[mask]-pred, axis=2).mean(axis=0) / np.sqrt(g)
                scores[str(group)][k] = value
                if k in summary["scores"]:
                    reported = np.array(summary["per_group"][str(group)][k])
                    largest_error = max(largest_error, np.max(np.abs(value-reported)))
                    count += 2
    assert len(scores) == summary["n_groups"]
    shuffles = [np.mean([o[f"shuffle{j}"][1] for o in scores.values()]) for j in range(32)]
    random_error = np.abs(np.array(shuffles)-summary["matched_random_axis_48h"]).max()
    assert max(random_error,largest_error,worst_projection) < 2.e-7
    return dict(groups=len(scores), per_group_values=count, matched_random_scores=32,
                max_group_error=largest_error, max_random_error=random_error,
                max_projection_error=worst_projection,
                matched_random_no_worse=int(np.sum(np.array(shuffles)<=summary["scores"]["projected"][1])))


if __name__ == "__main__":
    result={name:audit(name) for name in ("strober","tcell","tcell4","sleep","rat","late","cuomo")}
    Path("projected-replay.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=1))
