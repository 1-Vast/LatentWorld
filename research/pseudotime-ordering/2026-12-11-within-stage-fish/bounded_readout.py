"""Check whether out-of-range probabilities explain the matched diagnostic."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def audit(path):
    loss = defaultdict(list)
    outside = defaultdict(lambda: [0, 0])
    for row in json.loads(path.read_text()):
        budget = "full" if row["budget"] == "all" else "half"
        group = f'{budget}_{row["split"]}'
        for name, dynamics in row["dynamics"].items():
            end = (np.asarray(dynamics["origin"])+np.asarray(dynamics["equilibrium"]))/2
            y = np.clip(end, 0, 1)
            outside[group, name][0] += int(((end < 0) | (end > 1)).sum())
            outside[group, name][1] += end.size
            squared = (y[:, 2]-y[:, 0]-np.asarray(row["truth"]))**2
            for u, err in zip(row["held"], squared):
                loss[group, name, u].append(err)
    report = {}
    for (group, name), (n_bad, n) in outside.items():
        by_unit = [np.mean(v, axis=0) for k, v in loss.items() if k[:2] == (group, name)]
        detail = np.mean(by_unit, axis=0)
        report.setdefault(group, {})[name] = dict(branch_q=float(np.sqrt(detail[0])),
             branch_marker=float(np.sqrt(detail[1:].mean())), n_out_of_range=n_bad, n_total=n)
    return report


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
