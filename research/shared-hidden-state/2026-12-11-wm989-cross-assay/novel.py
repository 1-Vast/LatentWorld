"""Rescore the expanded-cut clones outside the old terminal RNA registry."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from barcode_state import ACTIONS


def run(root, old):
    with np.load(old, allow_pickle=False) as f:
        previous = np.unique(f["clone"])
    folds = []
    totals = defaultdict(lambda: defaultdict(list))
    for path in sorted((root/"folds").glob("*.npz")):
        h, mode, p, fold, a, b = path.stem.split("_")
        scope = h+"_"+mode
        prefix = ACTIONS[int(p)]
        pair = "/".join((ACTIONS[int(a)], ACTIONS[int(b)]))
        with np.load(path, allow_pickle=False) as f:
            sel = ~np.isin(f["clones"], previous)
            n = int(sel.sum())
            if n < 2:
                continue
            res = {}
            for part in ("pooled", "primary", "remainder"):
                y = f["truth_"+part][sel]
                if not np.isfinite(y).all():
                    continue
                by_model = {}
                for tag in f.files:
                    if tag.startswith("pred_"):
                        m = tag.removeprefix("pred_")
                        d = f[tag][sel]-y
                        by_model[m] = float(np.mean((d-d.mean())**2))
                res[part] = by_model
                for m, score in by_model.items():
                    totals[scope, part][prefix, pair, m].append((n, score))
            folds.append(dict(scope=scope, prefix=prefix, pair=pair, fold=int(fold), groups=n, mse=res))
    reduction = {}
    for (scope, part), samples in totals.items():
        pooled = defaultdict(list)
        for (_, _, m), rows in samples.items():
            pooled[m].append(sum(w*v for w, v in rows)/sum(w for w, _ in rows))
        reduction[f"{scope}/{part}"] = {m: float(np.sqrt(np.mean(s))) for m, s in pooled.items()}
    return {"totals": reduction, "folds": folds}


if __name__ == "__main__":
    print(json.dumps(run(*(Path(v) for v in sys.argv[1:])), indent=2))
