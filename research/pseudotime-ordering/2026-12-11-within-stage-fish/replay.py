"""Recompute held-out scores from saved states and independently check the rerun."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def verify(root):
    reference = json.loads((root / "results.json").read_text())["main"]
    rows = json.loads((root / "predictions.json").read_text())
    loss = defaultdict(list)
    errors = []
    n = 0
    low, high = float("inf"), float("-inf")
    for row in rows:
        target = np.asarray(row["truth"])
        budget = "full" if row["budget"] == "all" else "half"
        for name, dynamics in row["dynamics"].items():
            origin = np.asarray(dynamics["origin"])
            eq = np.asarray(dynamics["equilibrium"])
            saved_mid = np.asarray(dynamics["mid"])
            end = (origin + eq) / 2
            low, high = min(low, float(end.min())), max(high, float(end.max()))
            other = (saved_mid - eq) / np.sqrt(2) + eq
            errors.append(np.max(np.abs(end-other)))
            contrast = end[:, -1] - end[:, 0]
            errors.append(np.max(np.abs(contrast-np.asarray(row["predictions"][name]))))
            n += len(contrast)
        for name, p in row["predictions"].items():
            for unit, er in zip(row["held"], (np.asarray(p)-target)**2):
                loss[f'{budget}_{row["split"]}', name, unit].append(er)
    parity = defaultdict(list)
    for (mode, name, unit), values in loss.items():
        ms = np.mean(values, axis=0)
        parity[mode, name].append(ms)
        errors.append(abs(np.sqrt(ms[0])-reference[mode][name]["by_culture_q"][str(unit)]))
    for (mode, name), values in parity.items():
        ms = np.mean(values, axis=0)
        errors.append(abs(np.sqrt(ms[0])-reference[mode][name]["branch_q"]))
        errors.append(abs(np.sqrt(ms[1:].mean())-reference[mode][name]["branch_marker"]))
    worst = float(max(errors))
    assert worst < 1e-12
    return dict(folds=len(rows), recovered_branches=n, checked_totals=2*len(parity), max_error=worst,
                forecast_scalar_range=[low, high])


if __name__ == "__main__":
    first, second = (Path(p) for p in sys.argv[1:3])
    v = verify(first)
    w = verify(second)
    for key in ("folds", "recovered_branches", "checked_totals"):
        assert v[key] == w[key]
    def scalars(p):
        report = json.loads((p / "results.json").read_text())["main"]
        for detail in report.values():
            if isinstance(detail, list):
                yield from detail
                continue
            for method in detail.values():
                yield method["branch_q"]
                yield method["branch_marker"]
                yield from method["by_culture_q"].values()
    delta = float(np.max(np.abs(np.array(list(scalars(first)))-np.array(list(scalars(second))))))
    assert delta < 1e-12
    v["max_report_difference_after_refit"] = delta
    print(json.dumps(v, indent=2, allow_nan=False))
