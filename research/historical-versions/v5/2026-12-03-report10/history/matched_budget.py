"""Audit the full and direct 24-minute models with equal search budgets."""
import argparse
import json
from pathlib import Path

import numpy as np

from erk import HORIZON, context, load_panels, predict, score, train, windows


def validation(model, panels, label):
    errors = []
    for (w, _, _), p in panels.items():
        sq = []
        for t in windows(p, w):
            y, past, future = context(p, t, HORIZON)
            sq.append((predict(model, label, y, past, future) - p[0][:,t:t+HORIZON])**2)
        errors.append(float(np.sqrt(np.mean(sq))))
    return float(np.mean(errors))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("paths", type=Path, nargs=3)
    args = parser.parse_args()
    panels = load_panels(args.paths)
    dev = {label:{} for label in ("open", "direct", "recent")}
    for a in (0.001, 0.01, 0.1, 1.0):
        per = {label:[] for label in dev}
        for rep in (1,2,3):
            held = {k:v for k,v in panels.items() if k[1]==rep and k[2]==1}
            models = train({k:v for k,v in panels.items() if k[1]!=rep}, a)
            for label in dev:
                per[label].append(validation(models, held, label))
        for label,vals in per.items():
            dev[label][a]=float(np.mean(vals))
    chosen = {label:min(scores,key=scores.get) for label,scores in dev.items()}
    models = {key:train(panels, a)[key] for key,a in chosen.items()}
    results,_ = score(panels,models)
    (args.out/"matched_budget.json").write_text(json.dumps(
        dict(cv=dev,selected=chosen,scores=results),indent=2)+"\n",encoding="utf8")
    print({k:v["mean"] for k,v in results.items() if k.startswith("all:")})


if __name__=="__main__":
    main()
