"""Independently score branch predictions from registered physical wells and image times."""

import argparse
import json
from pathlib import Path

import numpy as np


def check(data, run):
    score = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    rows = json.loads((run / "predictions.json").read_text(encoding="utf-8"))
    assert len(rows) == 96
    assert len({(r["plate"], r["well"]) for r in rows}) == 72
    packages = {name: [] for name in ("linear", "mode", "feedback")}
    with np.load(data, allow_pickle=False) as f:
        idx = {(p, w): i for i, (p, w) in enumerate(zip(f["plate"], f["well"]))}
        for r in rows:
            j = idx[r["plate"], r["well"]]
            assert f["split"][j] == "test"
            start, stop = f["offset"][j:j+2]
            times, count = f["time_h"][start:stop], f["count"][start:stop]
            k = np.flatnonzero(times == r["actual_cut_h"])
            e = np.flatnonzero(times == r["target_h"])
            assert k.size == e.size == 1
            y = np.log1p(count[e]) - np.log1p(count[k])
            np.testing.assert_allclose(y, r["observed"], atol=1e-13, rtol=0)
        for item in score["menus"]:
            samples = [r for r in rows if r["menu"] == f'{item["plate"]}/{item["redose_pulses"]}']
            arms = {i: [r for r in samples if r["act"] == i] for i in (0, 1)}
            assert all(len(v) == 12 for v in arms.values())
            assert len({r["target_h"] for r in samples}) == len({r["actual_cut_h"] for r in samples}) == 1
            actual = [np.mean([r["observed"] for r in arms[a]]) for a in (0, 1)]
            difference = float(actual[1] - actual[0])
            np.testing.assert_allclose(difference, item["observed"], atol=1e-13, rtol=0)
            for method, metrics in item["scores"].items():
                effects = np.array([r["redose"][method] - r["stop"][method] for r in samples])
                errors = [[(r["observed"] - r[arm][method])**2 for r in arms[a]]
                          for a, arm in enumerate(("stop", "redose"))]
                d = float(effects.mean())
                np.testing.assert_allclose([d, abs(d-difference), np.sqrt(np.mean(errors))],
                                           [metrics["branch"], metrics["abs_branch_error"], metrics["factual_rmse"]],
                                           atol=1e-13, rtol=0)
                if method in packages:
                    packages[method].append(dict(menu=f'{item["plate"]}/{item["redose_pulses"]}',
                                                 spread=float(np.ptp(effects)),
                                                 skip_branch=abs(d-item["scores"][method+"_skip"]["branch"])))

    for variant in packages:
        assert max(row["spread"] for row in packages[variant]) < 1e-10
    assert max(row["skip_branch"] for row in packages["linear"]) < 1e-10
    return dict(physical_test_wells=72, scored_well_queries=96, matched_menus=4, consistency=packages)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "run", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    report = check(args.data, args.run)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
