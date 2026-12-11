"""Joint D4 embargo of both measured three-corner contrasts."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from fit import (CONT, HORIZONS, MODELS, Flow, directions, direct, quantile, read_data, sampled,
                 score, split_name, train_model, training_edges)


FAMILIES = {
    "CHIR": (split_name(1.5), split_name(2.), CONT),
    "FGF_PD": ("CHIR 2-5 FGF 2-3.5", "CHIR 2-5 FGF 2-4", "CHIR 2-5 FGF 2-5"),
}


def embargo(paths, plans):
    full = training_edges(paths, plans, set(), set())
    block = {paths[name][2.] for routes in FAMILIES.values() for name in routes}
    while True:
        expanded = block | {b for a, b, _ in full if a in block}
        if expanded == block:
            break
        block = expanded
    edges = training_edges(paths, plans, set(), block)
    assert len(block) == 17 and len(edges) == 23
    return edges, block


def evaluate(data, paths, plans, out):
    edges, blocked = embargo(paths, plans)
    fs = sorted({v for a, b, _ in edges for v in (a, b)})
    x = np.concatenate([data[n] for n in fs])
    mu, sd = x.mean(0), x.std(0)
    standard = {n: (p - mu) / sd for n, p in data.items()}
    points = sampled(standard, fs)
    a, b, flags = zip(*edges)
    x, y = np.stack([points[n] for n in a]), np.stack([points[n] for n in b])
    means = np.stack([standard[n].mean(0) for n in fs])
    _, _, v = np.linalg.svd(means - means.mean(0), full_matrices=False)
    eval_axis = directions(121, 16, True)
    train_axis = directions(73, 8, True)
    qs = {n: quantile(p, eval_axis) for n, p in standard.items()}
    arr = {"offset": mu, "scale": sd, "axes": eval_axis}
    results = {"protected_files": sorted(blocked), "train_files": fs, "edge_count": len(edges),
               "by_action": {"".join(map(str, p)): n for p, n in sorted(Counter(flags).items())},
               "optimization": {}, "comparisons": {}}
    models = {}
    for symbol, feedback in MODELS:
        key = symbol + ("_feedback" if feedback else "")
        field, results["optimization"][key] = train_model(symbol, feedback, x, y, list(flags), v[0], train_axis)
        models[key] = Flow(field)
        for index, val in enumerate("Abc"):
            arr[key + "_" + val] = np.stack([p[index] for p in field.values()])
    for tag, (early, late, keep) in FAMILIES.items():
        assert len({paths[n][1.5] for n in (early, late, keep)}) == 1
        assert paths[late][2.] == paths[keep][2.]
        plain = standard[paths[late][1.5]]
        order = np.random.default_rng(504).permutation(len(plain))
        first, rest = np.split(order, 2)
        for kind, routes in (("history", (early, late)), ("fork", (late, keep))):
            key = tag + "_" + kind
            comparison = {}
            results["comparisons"][key] = comparison
            measured = [standard[paths[n][2.]] for n in routes]
            root_truth = np.array([quantile(m[rest], eval_axis) for m in measured])
            truth = np.array([[qs[paths[n][2. + h]] for h in HORIZONS] for n in routes])
            arr[key + "_truth"] = truth
            arr[key + "_root_truth"] = root_truth

            def add(name, yq, root_q):
                comparison[name] = score(yq, truth, root_q, root_truth)
                arr[key + "_" + name + "_pred"] = yq
                arr[key + "_" + name + "_cut"] = root_q

            templates = direct(fs, paths, plans, routes, 2., qs)
            for name, (pred, root) in templates.items():
                add(name, pred, root)
            z, r = templates["direct_nearest"]
            add("zero_contrast", np.broadcast_to(z[1], truth.shape), np.stack([r[1], r[1]]))
            for label, flow in models.items():
                # Split D3.5 and D4 measurement budgets give 3,600 input events in either mode.
                opened = [flow.move(plain[first], 1.5, 2., plans[n]) for n in routes]
                delta = [m[first].mean(0) - s.mean(0) for m, s in zip(measured, opened)]
                variants = {"open": opened, "skip": [plain[first], plain[first]],
                            "measured": [m[first] for m in measured],
                            "mean_update": [o + d for o, d in zip(opened, delta)]}
                if kind == "history":
                    variants["swap_innovation"] = [o + d for o, d in zip(opened, delta[::-1])]
                    variants["swap_measured"] = [m[first] for m in measured[::-1]]
                for mode, states in variants.items():
                    forecast = np.array([[flow.move(s, 2., 2. + h, plans[n]) for h in HORIZONS]
                                         for n, s in zip(routes, states)])
                    yq = np.array([[quantile(k, eval_axis) for k in z] for z in forecast])
                    root = np.array([quantile(s, eval_axis) for s in states])
                    if mode in ("open", "measured", "mean_update"):
                        arr[key + "_" + label + "_" + mode + "_particles"] = forecast
                    add(label + "_" + mode, yq, root)
    np.savez_compressed(out / "predictions.npz", **arr)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    result = evaluate(*read_data(args.source), args.out)
    (args.out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
