"""Learn two adjacent transitions on disjoint donors and score observed endpoints."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent


def centered_edge(source, target):
    return source.mean(0), target.mean(0), source - source.mean(0), target - target.mean(0)


def fit_strength(edges):
    # Least squares for one coefficient on within-interval centered RNA means.
    numerator = sum(float(np.sum(x*y)) for _, _, x, y in edges)
    denominator = sum(float(np.sum(x*x)) for _, _, x, y in edges)
    return float(np.clip(numerator / denominator if denominator else 0., 0., 1.))


def step(x, edge, strength):
    return edge[1] + strength * (x-edge[0])


def score_fold(means, counts, donor, unit, train, test, flip):
    identity = np.unique(donor[train])
    order = np.random.default_rng(419).permutation(identity)
    first = np.isin(donor, order[flip::2])
    masks = [train & first & (counts[:, :2] >= 10).all(1),
             train & ~first & (counts[:, 1:] >= 10).all(1)]
    baseline = train & (counts[:, [0, 2]] >= 10).all(1)
    test = test & (counts[:, [0, 2]] >= 10).all(1)
    receipt = {"train_edges": [int(m.sum()) for m in masks],
               "direct_train": int(baseline.sum()), "test": int(test.sum()),
               "test_missing_midpoint": int((test & (counts[:, 1] < 10)).sum()),
               "train_edges_donor_intersection": len(set(donor[masks[0]]) & set(donor[masks[1]])),
               "train_test_donor_intersection": len(set(donor[train]) & set(donor[test]))}
    assert receipt["train_edges_donor_intersection"] == receipt["train_test_donor_intersection"] == 0
    if not (masks[0].any() and masks[1].any() and baseline.any() and test.any()):
        return receipt
    edges = [centered_edge(means[m, t], means[m, t+1]) for t, m in enumerate(masks)]
    strength = fit_strength(edges)
    direct = centered_edge(means[baseline, 0], means[baseline, 2])
    source, truth = means[test, 0], means[test, 2]
    open_loop = step(step(source, edges[0], strength), edges[1], strength)
    predictions = {"open": open_loop, "matched_stage": np.broadcast_to(edges[1][1], truth.shape),
                   "persistence": source, "direct_long": step(source, direct, fit_strength([direct])),
                   "direct_stage": np.broadcast_to(direct[1], truth.shape)}
    receipt["shared_strength"] = strength
    receipt["test_indices"] = np.flatnonzero(test).tolist()
    receipt["by_unit"] = {}
    for block in np.unique(unit[test]):
        take = unit[test] == block
        receipt["by_unit"][str(block)] = {k: float(np.sqrt(np.square(v[take] - truth[take]).mean()))
                                         for k, v in predictions.items()}
    # Score each local step where the *actual* source and target are available.
    receipt["individual_steps"] = []
    for t in (0, 1):
        eligible = np.isin(unit, np.unique(unit[test])) & (counts[:, t:t+2] >= 10).all(1)
        eligible &= np.isin(donor, donor[test])  # restrict to tested donors for this diagnostic
        if eligible.any():
            pred = step(means[eligible, t], edges[t], strength)
            receipt["individual_steps"].append({"n": int(eligible.sum()),
                "rmse": float(np.sqrt(np.square(pred - means[eligible, t+1]).mean()))})
        else:
            receipt["individual_steps"].append({"n": 0})
    return receipt


def score(data, study, exclude=()):
    counts = data["counts"][:, :3]
    means = data["mean"][:, :3]
    unit, donor = data["unit"], data["donor"]
    if study == "Jerber":
        donor = np.array([re.fullmatch(r"HPSI\d+i-([a-z]{4})_\d+", d, re.I)[1].lower() for d in donor])
    eligible = ~np.isin(donor, list(exclude))
    total = (counts[:, [0, 2]] >= 10).all(1)
    if study == "Cuomo":
        folds = [("held_experiments", eligible & (unit == "expt_09"), eligible & (unit != "expt_09"))]
    else:
        folds = [(str(held), eligible & (unit != held), eligible & (unit == held))
                 for held in np.unique(unit[eligible & total])]
    out = {}
    for flip in (0, 1):
        results = {label: score_fold(means, counts, donor, unit, train, test, flip)
                   for label, train, test in folds}
        scores = [row for fold in results.values() for row in fold.get("by_unit", {}).values()]
        out[str(flip)] = {"folds": results, "macro": {name: float(np.mean([r[name] for r in scores]))
                                                     for name in scores[0]} if scores else {}}
    return out


if __name__ == "__main__":
    cuomo = HERE / "cuomo.npz"
    jerber = HERE / "jerber_means.npz"
    with np.load(cuomo) as c, np.load(jerber) as j:
        out = {"Cuomo": score(c, "Cuomo"), "Jerber": score(j, "Jerber"),
               "Jerber_excluding_Cuomo_donors": score(j, "Jerber", np.unique(c["donor"])),
               "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (cuomo, jerber)}}
    (HERE/"results.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf8")
