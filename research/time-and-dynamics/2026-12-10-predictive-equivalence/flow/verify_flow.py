"""Rescore remote artifacts in NumPy against raw expression, including all matched swaps."""
import argparse
import json
from pathlib import Path

import numpy as np


def main(archive, external, out):
    summary = json.loads((out / "summary.json").read_text())
    with np.load(out / "frozen.npz") as base:
        genes = base["genes"]
    actual, groups = [], []
    for file in (archive, external):
        with np.load(file) as d:
            assert d["target_observed"][:, genes].all()
            groups.extend(d["group_id"])
            for v, mask in zip(d["target_x"], d["target_valid"]):
                actual.append(np.quantile(v[mask][:, genes], [.1, .3, .5, .7, .9], axis=0).T)
    actual, groups = np.stack(actual), np.asarray(groups)
    biggest, checks, cases = 0., 0, {}
    for arm, summaries in summary.items():
        with np.load(out / (arm + ".npz")) as d:
            for tag, metrics in summaries.items():
                def arr(key):
                    return d[tag + "/" + key]
                rows = arr("rows")
                expected, labels = actual[rows[:, -1]], groups[rows[:, 0]]
                np.testing.assert_array_equal(arr("truth"), expected)
                np.testing.assert_array_equal(arr("group"), labels)
                cases[tag] = [len(rows), len(np.unique(labels))]
                for key, records in metrics.items():
                    p = arr(key)
                    owner = arr("swap_owner") if key.endswith("/swap") else np.arange(len(rows))
                    for panel, index in (("all", slice(None)), ("tuned", slice(None,None,2)), ("reserved", slice(1,None,2))):
                        errors = np.sqrt(np.square(p[:,index] - expected[owner,index]).mean(axis=(1,2)))
                        each = [errors[owner == i].mean() for i in range(len(rows))]
                        by = {g: np.mean(np.asarray(each)[labels == g]) for g in set(labels)}
                        ref = records[panel]
                        diffs = [abs(by[g] - ref["groups"][g]) for g in by]
                        diffs.append(abs(np.mean(list(by.values())) - ref["mean"]))
                        biggest = max(biggest, *diffs)
                        checks += len(diffs)
    assert biggest < 1e-7
    (out / "verification.json").write_text(json.dumps(dict(scores_checked=checks,
        max_absolute_error=biggest, windows_and_groups=cases), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("archive", "external", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    main(a.archive,a.external,a.out)
