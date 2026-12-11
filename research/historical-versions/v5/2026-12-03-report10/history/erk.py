"""Compare 10-minute ERK forecasts and swap only visible history."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HISTORY = 24
HORIZON = 10
BITS = np.array(list("1011010011110000101"), dtype=int)


def load_panels(paths):
    panels = {}
    for view, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as data:
            for name in sorted(k[:-2] for k in data if k.endswith("_y")):
                if view:
                    width, rep, variant = 10, int(name[1:]), view
                else:
                    width, rep, variant = [int(s[1:]) for s in name.split("_")]
                light = data[name + "_light"].astype(float)
                times = data[name + "_time"]
                y = data[name + "_y"].astype(float)
                assert np.all(np.isfinite(y)) and np.all(np.diff(times) == 1)
                template = np.zeros(width * 18 + 1)
                template[::width] = BITS if variant == 1 else 1 - BITS
                origins = [i for i in range(len(light) - len(template) + 1)
                           if np.array_equal(light[i:i+len(template)], template)]
                origin, = origins
                assert times[0] == 0
                panels[width, rep, variant] = (y, light, origin)
    return panels


def windows(panel, width):
    y, light, origin = panel
    stop = origin + 19 * width - HORIZON + 1
    return range(origin + HISTORY, stop, 3)


def context(panel, t, horizon):
    y, inputs, _ = panel
    return (y[:, t-HISTORY:t],
            np.broadcast_to(inputs[t-HISTORY:t], (len(y), HISTORY)),
            np.broadcast_to(inputs[t:t+horizon], (len(y), horizon)))


def features(y, past, future, full=True):
    latest = y[:, -1:]
    parts = [latest, past[:, -4:], future]
    if full:
        parts.extend([y[:, :-1] - latest, past[:, :-4]])
    return np.column_stack(parts)


def train(panels, penalty=0.001):
    stats = {}

    def add(label, x, y):
        if label not in stats:
            stats[label] = [0, np.zeros(x.shape[1]), np.zeros(y.shape[1]),
                            np.zeros((x.shape[1], x.shape[1])), np.zeros((x.shape[1], y.shape[1]))]
        acc = stats[label]
        acc[0] += len(x)
        acc[1] += x.sum(axis=0)
        acc[2] += y.sum(axis=0)
        acc[3] += x.T @ x
        acc[4] += x.T @ y

    for (width, rep, view), panel in panels.items():
        if rep > 3 or view != 1:
            continue
        for t in windows(panel, width):
            y, past, future = context(panel, t, HORIZON)
            target = panel[0][:, t:t+HORIZON] - y[:, -1:]
            for label in ("recent", "direct"):
                add(label, features(y, past, future, label == "direct"), target)
            for h in range(HORIZON):
                y0, past0, future0 = context(panel, t+h, 1)
                add("open", features(y0, past0, future0), panel[0][:, t+h:t+h+1] - y0[:, -1:])
    models = {}
    for label, (n, sx, sy, xx, xy) in stats.items():
        mean = sx / n
        cov = xx / n - np.outer(mean, mean)
        scale = np.sqrt(np.maximum(np.diag(cov), 0))
        scale[scale < 1e-9] = 1
        coef = np.linalg.solve(cov + np.diag(penalty * scale**2),
                               xy / n - np.outer(mean, sy/n))
        models[label] = (coef, sy / n - mean @ coef)
    return models


def predict(model, label, y, past, future):
    coef, bias = model[label]
    if label in ("recent", "direct"):
        return y[:, -1:] + features(y, past, future, label == "direct") @ coef + bias
    outputs = []
    for h in range(future.shape[1]):
        u = future[:, h:h+1]
        value = y[:, -1:] + features(y, past, u) @ coef + bias
        outputs.append(value)
        y = np.column_stack([y[:, 1:], value])
        past = np.column_stack([past[:, 1:], u])
    return np.column_stack(outputs)


def score(panels, models):
    totals = {}
    counts = {}
    records = []

    def record(label, key, t, pred, actual):
        index = (label, key)
        err = (pred - actual)**2
        totals[index] = totals.get(index, 0) + err.sum()
        counts[index] = counts.get(index, 0) + err.size
        records.append((label, *key, t, float(err.sum()), int(err.size)))

    def nearest(current, alternate, same):
        distance = np.abs(current[:, None] - alternate[None, :])
        if same:
            np.fill_diagonal(distance, np.inf)
        selected = distance.argmin(axis=1)
        accept = distance[np.arange(len(current)), selected] <= 0.025
        return np.flatnonzero(accept), selected[accept]

    for key, panel in panels.items():
        width, rep, variant = key
        if rep < 4 or variant != 2:
            continue
        alternate = panels[width, rep, 1]
        assert panel[2] == alternate[2]
        for t in windows(panel, width):
            y, past, future = context(panel, t, HORIZON)
            truth = panel[0][:, t:t+HORIZON]
            for label in models:
                record("all:"+label, key, t, predict(models, label, y, past, future), truth)
            record("all:persist", key, t, y[:, -1:], truth)
            for matching, other in (("within", panel), ("cross", alternate)):
                oy, opast, ofuture = context(other, t, HORIZON)
                if matching == "cross":
                    if (np.any(opast[0, -4:] != past[0, -4:]) or ofuture[0, 0] != future[0, 0]
                            or not np.any(opast[0, :-4] != past[0, :-4])):
                        continue
                mine, theirs = nearest(y[:, -1], oy[:, -1], matching == "within")
                if not len(mine):
                    continue
                own = y[mine]
                swapped = oy[theirs] - oy[theirs, -1:] + own[:, -1:]
                for label in ("direct", "open"):
                    unchanged = predict(models, label, own, past[mine], future[mine])
                    record(matching+":"+label+":own", key, t, unchanged, truth[mine])
                    for tag, sh, sa in (("reporter", swapped, past[mine]),
                                        ("light", own, opast[theirs]), ("both", swapped, opast[theirs])):
                        if matching == "within" and tag != "reporter":
                            continue
                        record(matching+":"+label+":"+tag, key, t,
                               predict(models, label, sh, sa, future[mine]), truth[mine])
                if matching == "cross" and future[0].sum() != ofuture[0].sum():
                    for label in models:
                        expected = (truth[mine] - own[:, -1:]) - (
                            other[0][theirs, t:t+HORIZON] - oy[theirs, -1:])
                        pred1 = predict(models, label, own, past[mine], future[mine])
                        pred2 = predict(models, label, oy[theirs], opast[theirs], ofuture[theirs])
                        record("branch:"+label, key, t, (pred1-own[:, -1:])-(pred2-oy[theirs, -1:]), expected)
                    record("branch:zero", key, t, np.zeros_like(expected), expected)
    results = {}
    for label in sorted({label for label, key in totals}):
        panel_rmse = {f"p{w}_r{r}_v{v}": float(np.sqrt(total/counts[label, (w,r,v)]))
                      for (method, (w,r,v)), total in totals.items() if method == label}
        rep_rmse = {str(rep): float(np.mean([s for k, s in panel_rmse.items() if f"_r{rep}_" in k]))
                    for rep in (4,5)}
        selected = [row for row in records if row[0] == label]
        results[label] = dict(by_panel=panel_rmse, by_repeat=rep_rmse,
                              mean=float(np.mean(list(rep_rmse.values()))), landmarks=len(selected),
                              track_windows=sum(row[-1] for row in selected)//HORIZON)
    return results, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("paths", type=Path, nargs=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panels = load_panels(args.paths)
    result, records = score(panels, train(panels))
    data = dict(scores=result, sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.paths},
                train=[list(k) for k in sorted(panels) if k[1] <= 3 and k[2] == 1],
                test=[list(k) for k in sorted(panels) if k[1] >= 4 and k[2] == 2])
    (args.out / "scores.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    keys = ("method", "width", "repeat", "view", "minute", "sse", "n")
    np.savez_compressed(args.out / "landmarks.npz",
                        **{k:np.asarray([row[i] for row in records]) for i,k in enumerate(keys)})
    print({k:round(v["mean"],6) for k,v in result.items()})


if __name__ == "__main__":
    main()
