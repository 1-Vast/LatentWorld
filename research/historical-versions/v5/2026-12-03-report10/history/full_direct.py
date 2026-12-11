"""A complete measured prefix direct model and a tuned short-prefix control."""
import argparse
import json
from pathlib import Path

import numpy as np

from erk import HORIZON, context, features, load_panels, windows


def design(panel, width, prefix, size):
    y, inputs, _ = panel
    xs, ys = [], []
    for t in windows(panel, width):
        hist, past, future = context(panel, t, HORIZON)
        last = hist[:, -1:]
        if prefix == "all":
            row = np.zeros((len(y), 2 + size*2 + HORIZON), dtype=float)
            row[:, 0:1] = last
            row[:, 1] = t
            row[:, 2:2+t] = (y[:, :t] - last)[:, ::-1]
            row[:, 2+size:2+size+t] = inputs[:t][::-1]
            row[:, -HORIZON:] = future
        else:
            row = features(hist, past, future)
        xs.append(row)
        ys.append(y[:, t:t+HORIZON] - last)
    return np.column_stack([np.ones(sum(len(a) for a in xs)), np.concatenate(xs)]), np.concatenate(ys)


def fit(stats, alpha):
    xx, xy = sum(s[0] for s in stats), sum(s[1] for s in stats)
    n = xx[0, 0]
    v = np.diag(xx)[1:] - xx[0,1:]**2/n
    v[v < 1e-12*n] = n
    xx += np.diag(np.r_[0.,alpha*v])
    return np.linalg.solve(xx,xy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("paths", type=Path, nargs=3)
    args = parser.parse_args()
    panels = load_panels(args.paths)
    train = [k for k in panels if k[1]<=3 and k[2]==1]
    test = [k for k in panels if k[1]>=4 and k[2]==2]
    size = max(max(windows(panels[k], k[0])) for k in train)
    assert all(max(windows(panels[k], k[0])) <= size for k in test)
    scores = {}
    for prefix in ("all", "24min"):
        stats = {}
        for key in train:
            x,y = design(panels[key], key[0], prefix, size)
            stats[key] = (x.T @ x, x.T @ y, float((y*y).sum()), y.size)
        dev = {}
        for a in (0.001, 0.01, 0.1, 1.0):
            errors = []
            for rep in (1,2,3):
                coef = fit([s for k,s in stats.items() if k[1]!=rep], a)
                for k,(xx,xy,yy,count) in stats.items():
                    if k[1]==rep:
                        sse = np.sum(coef*(xx@coef)) - 2*np.sum(xy*coef) + yy
                        errors.append(np.sqrt(sse / count))
            dev[a] = float(np.mean(errors))
        a = min(dev,key=dev.get)
        coef = fit(list(stats.values()),a)
        byrep = {}
        bypanel = {}
        for rep in (4,5):
            vals = []
            for key in test:
                if key[1]!=rep:
                    continue
                x,y = design(panels[key], key[0], prefix, size)
                rmse = float(np.sqrt(np.mean((x @ coef-y)**2)))
                vals.append(rmse)
                bypanel[str(key)] = rmse
            byrep[rep] = float(np.mean(vals))
        scores[prefix] = dict(selected=a, cv=dev, by_rep=byrep, by_panel=bypanel,
                              mean=float(np.mean(list(byrep.values()))))
    print({k:v["mean"] for k,v in scores.items()})
    (args.out / "full_direct.json").write_text(json.dumps(scores,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
