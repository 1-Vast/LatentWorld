"""Verify the stored update and score matched direct shrinkage comparators."""

import argparse
import json
from pathlib import Path

import numpy as np


def verify(late, output):
    rows = json.loads((late/"scores.json").read_text(encoding="utf-8"))["folds"]
    maximum = 0.0
    groups = {0: [], 1: [], 2: []}
    for record in rows:
        i, j = record["early_hold"]
        k = record["late_hold"]
        with np.load(late/f"fold_{i}_{j}_{k}.npz", allow_pickle=False) as f:
            cut, target, early = f["cut"], f["day92"], f["early_baseline"]
            q = record["observed_q"]
            displacement = cut-early
            direct_exp = early + q**(35/36)*displacement
            direct_linear = early + (1+(35/36)*(q-1))*displacement
            maximum = max(maximum, float(np.max(abs(direct_exp-f["late_full_flow"]))))
            methods = {"hold_cut": cut, "early_baseline": early, "direct_exponential_shrinkage": direct_exp,
                       "direct_linear_shrinkage": direct_linear, "stored_shared_flow": f["late_full_flow"]}
            result = {name: float(np.mean((target-x)**2)) for name, x in methods.items()}
            for name in ("hold_cut", "early_baseline"):
                assert np.isclose(result[name], record["models"][name]["day92_endpoint_mse"], atol=1e-12)
            assert np.isclose(result["stored_shared_flow"], record["models"]["late_full_flow"]["day92_endpoint_mse"],
                              atol=1e-12)
            groups[k].append(result)
    assert maximum < 1e-12 and len(rows) == 27
    groups["all"] = [r for k in range(3) for r in groups[k]]
    summary = {str(k): {name: float(np.sqrt(np.mean([d[name] for d in values]))) for name in values[0]}
               for k, values in groups.items()}
    summary["held_fold_wins_over"] = {ref: sum(r["stored_shared_flow"] < r[ref] for r in groups["all"])
                                      for ref in ("hold_cut", "early_baseline", "direct_linear_shrinkage")}
    output.write_text(json.dumps({"folds": len(rows), "rmse_by_cut_mouse_and_all": summary,
                                  "shared_flow_vs_direct_exponential_max_error": maximum},indent=2)+"\n",
                      encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    verify(args.fit, args.out)
