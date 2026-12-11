"""Find shallow branch windows that can supervise post-withdrawal shape."""

import json
from pathlib import Path
import sys

import numpy as np

from branch_fit import menus
from serial_flow import load


def run(source):
    train = [c for c in load(source/"panels/howard_trajectories.npz") if c.split == "train"]
    fits = json.loads((source/"runs/branch/summary.json").read_text(encoding="utf-8"))
    declared = menus(train)
    assert len(fits["training_menus"]) == len(declared) == 12
    for left, right in zip(fits["training_menus"], declared):
        assert (left["plate"],left["decision"]) == (right["plate"],right["decision"])
    results = {}
    for endpoint in (72., 96., 120.):
        chosen = []
        for menu in declared:
            decision = menu["decision"]
            clocks = np.array([48., endpoint])+decision
            records = []
            for c, arm, _, _ in menu["rows"]:
                actual = c.time[abs(c.time[:, None]-clocks).argmin(axis=0)]
                if (abs(actual-clocks) > 5.).any() or max(actual) > 360.:
                    continue
                if arm == 0 and len(c.pulse) > 1 and c.pulse[1][0] <= actual[-1]:
                    continue
                if arm == 1 and c.pulse[1][1] >= actual[0]:
                    continue
                p, k = c.time.searchsorted(actual)
                records.append((arm, actual.tolist(), float(c.count[k]-c.count[p])))
            arms = [[r for r in records if r[0] == a] for a in (0, 1)]
            if min(map(len, arms)) < 6:
                continue
            assert len({tuple(r[1]) for r in records}) == 1
            plate = menu["plate"]
            contrast = np.mean([r[2] for r in arms[1]])-np.mean([r[2] for r in arms[0]])
            chosen.append(dict(plate=plate, cut_h=decision, endpoints=records[0][1],
                               well_counts=list(map(len, arms)), post_withdrawal_branch_change=float(contrast)))
        results[str(int(endpoint))] = dict(menus=chosen, plates=sorted({r["plate"] for r in chosen}),
                                           positive=int(sum(r["post_withdrawal_branch_change"] > 0 for r in chosen)))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
