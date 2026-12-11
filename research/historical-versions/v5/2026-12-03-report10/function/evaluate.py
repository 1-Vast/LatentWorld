"""Score archived predictions against observed viability; no refitting or treatment design."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compare(rows):
    y = np.array([float(r["cv"]) for r in rows])
    p = np.array([float(r["p"]) for r in rows])
    selected = np.isclose(p, min(p), rtol=0, atol=1e-7)
    margins = np.sort(p)
    pairs = np.triu_indices(len(y), 1)
    dp, dy = p[pairs[0]]-p[pairs[1]], y[pairs[0]]-y[pairs[1]]
    valid = abs(dy) > 1e-7
    correct = np.where(abs(dp)<1e-7,.5,(dp*dy>0).astype(float))
    return dict(n=len(y),regret=float(y[selected].mean()-min(y)),
                random=float(y.mean()-min(y)), gap=float(margins[1]-margins[0]),
                branch_rmse=float(np.sqrt(np.mean((dp-dy)**2))),
                pair_accuracy=float(correct[valid].mean()) if valid.any() else None)


def score(path):
    rows = read(path)
    groups = defaultdict(list)
    for r in rows:
        groups[r["train_system"], r["system"], int(r["gen"])].append(r)
    results, coverage, matched = [], [], []
    for (source, destination, generation), group in sorted(groups.items()):
        assert generation >= 2 and len(group)>=2
        results.append(dict(source=source, target=destination, gen=generation, **compare(group)))
        if destination == "fac":
            by_times = defaultdict(list)
            for row in group:
                if row["seq"] in ("a","b"):
                    by_times[row["t0"],row["t1"]].append(row)
            for (first, second), candidates in by_times.items():
                if {r["seq"] for r in candidates} == {"a","b"}:
                    assert len(candidates)==2
                    matched.append(dict(source=source, target=destination, gen=generation, **compare(candidates)))
    for source, target in itertools.product(("fac","pdo"), repeat=2):
        items = [i for i in results if i["source"]==source and i["target"]==target]
        for gate in sorted({i["gap"] for i in items},reverse=True):
            passed = [i for i in items if i["gap"]>=gate-1e-7]
            coverage.append(dict(source=source,target=target,minimum_predicted_margin=gate,
                                 n=len(passed),coverage=len(passed)/len(items),
                                 mean_regret=float(np.mean([i["regret"] for i in passed])),
                                 random=float(np.mean([i["random"] for i in passed]))))
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), generations=results,
                risk_coverage=coverage, two_order_strict=matched)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(score(args.table),indent=2,allow_nan=False)+"\n")
