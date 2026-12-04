"""Prospective-state RNA rollout; fit uses training sources, infer uses origin only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DATA = Path("/root/autodl-tmp/lcw_horizon10_20261203/source")
PANELS = ("strober", "tcell", "rat", "tcell4")
GRID = [(kernel, keep, penalty) for kernel in ("linear", "rbf")
        for keep in (0., 1.) for penalty in (.1, 1., 10.)]
MODES = ("candidate", "direct", "ordinary_recursive", "scalar", "ridge", "permuted",
         "swapped", "terminal_only", "rollin", "direct_residual", "rich_direct")


def folds(groups, k):
    key = lambda i: hashlib.sha256(("20261204-memory-" + str(groups[i])).encode()).digest()
    order = sorted(range(len(groups)), key=key)
    return [np.array(order[i::k]) for i in range(k)]


def origin_rows(x, h):
    n, t, g = x.shape
    return x[:, :t-h].reshape(-1, g), np.tile(np.arange(t-h), n)


class Forecaster:
    def __init__(self, train, configs):
        self.mean = train.mean(0)
        centered = train - self.mean
        self.scale = np.maximum(.05, centered.std(axis=(0, 1)))
        self.params = {}
        n, t, g = train.shape
        for h, config in configs.items():
            kernel, keep, penalty = config
            a = centered[:, :-h].reshape(-1, g)
            y = centered[:, h:].reshape(-1, g)
            z = a/self.scale
            gram = z@z.T/g
            band = 1.
            if kernel == "rbf":
                dist = np.maximum(0, gram.diagonal()[:, None] + gram.diagonal() - 2*gram)
                band = max(.01, float(np.median(dist[dist > 0])) if np.any(dist > 0) else 1.)
                gram = np.exp(-dist/band)
            coef = np.linalg.solve(gram + penalty*np.eye(len(gram)), y - keep*a)
            self.params[h] = (kernel, keep, z, band, coef)

    def predict(self, a, stage, h):
        kernel, keep, z, band, coef = self.params[h]
        rel = a - self.mean[stage]
        query = rel/self.scale
        gram = query@z.T/z.shape[1]
        if kernel == "rbf":
            dist = np.maximum(0, np.mean(query**2, 1)[:, None] + np.mean(z**2, 1) - 2*gram)
            gram = np.exp(-dist/band)
        return self.mean[stage+h] + keep*rel + gram@coef


def select_base(x, groups):
    inner = folds(groups, min(3, len(groups)))
    risks = np.zeros((len(GRID), 3))
    for val in inner:
        tr = np.setdiff1d(np.arange(len(x)), val)
        for i, cfg in enumerate(GRID):
            base = Forecaster(x[tr], {h: cfg for h in (1, 2, 3)})
            for h in (1, 2, 3):
                a, phase = origin_rows(x[val], h)
                pred = base.predict(a, phase, h)
                truth = x[val, h:].reshape(pred.shape)
                risks[i, h-1] += np.sum(np.mean((truth-pred)**2, axis=1))
    return {h: GRID[int(np.argmin(risks[:, h-1]))] for h in (1, 2, 3)}, inner


def make_features(base, a, phase, h):
    prior = base.predict(a, phase, h)
    mid = base.predict(a, phase, 1)
    fresh = base.predict(mid, phase+1, h-1)
    return {
        "d": fresh - prior, "mid": mid-base.mean[phase+1],
        "q": a-base.mean[phase], "prior": prior, "fresh": fresh,
    }


def ridge(x, y):
    c = x.T@x
    pen = max(1e-8, float(np.trace(c)/len(c))*.5)
    return np.linalg.solve(c+pen*np.eye(len(c)), x.T@y)


def calibrate(x, configs, inner):
    records = {h: [] for h in (2, 3)}
    for val in inner:
        tr = np.setdiff1d(np.arange(len(x)), val)
        base = Forecaster(x[tr], configs)
        for h in (2, 3):
            a, p = origin_rows(x[val], h)
            rec = make_features(base, a, p, h)
            rec["y"] = x[val, h:].reshape(a.shape)
            records[h].append(rec)
    arrays = {h: {k: np.concatenate([r[k] for r in rs]) for k in rs[0]}
              for h, rs in records.items()}
    d = np.concatenate([s["d"] for s in arrays.values()])
    target = np.concatenate([s["y"]-s["prior"] for s in arrays.values()])
    vals, vec = np.linalg.eigh(d.T@d)
    projection = d@vec
    numerator = np.sum(projection*(target@vec), axis=0)
    gain = np.clip(numerator/(np.maximum(0, vals)+max(1e-8, np.mean(vals)*.5)), 0, 1)
    a = (vec*gain)@vec.T
    perm = np.random.default_rng(9384).permutation(len(a))
    result = {"candidate": a, "permuted": a[perm][:, perm], "ridge": ridge(d, target),
              "scalar": np.array(np.clip(np.sum(d*target)/max(np.sum(d*d), 1e-8), 0, 1))}
    for h, s in arrays.items():
        result[f"rollin{h}"] = ridge(s["mid"], s["y"]-s["fresh"])
        result[f"origin{h}"] = ridge(s["q"], s["y"]-s["prior"])
        f = np.concatenate((s["q"], s["d"], s["mid"]), axis=1)
        result[f"rich{h}"] = ridge(f, s["y"]-s["prior"])
    return result


def update(plan, fresh, mode, coef, batch):
    defect = fresh - plan
    if mode == "swapped":
        defect = np.roll(defect.reshape(batch, -1, defect.shape[-1]), 1, axis=0).reshape(defect.shape)
        return plan + defect@coef["candidate"]
    if mode == "scalar":
        return plan + defect*coef["scalar"]
    return plan + defect@coef[mode]


def rollout(base, a, phase, horizon, batch, mode, coef):
    plan = [base.predict(a, phase, i) for i in range(1, horizon+1)]
    if mode == "direct":
        return plan[-1]
    if mode in ("direct_residual", "rich_direct"):
        s = make_features(base, a, phase, horizon)
        if mode == "direct_residual":
            return s["prior"]+s["q"]@coef[f"origin{horizon}"]
        f = np.concatenate((s["q"], s["d"], s["mid"]), axis=1)
        return s["prior"]+f@coef[f"rich{horizon}"]
    for step in range(1, horizon):
        current = plan.pop(0)
        for j in range(len(plan)):
            fresh = base.predict(current, phase+step, j+1)
            if mode == "ordinary_recursive":
                plan[j] = fresh
            elif mode == "rollin":
                plan[j] = fresh + (current-base.mean[phase+step])@coef[f"rollin{j+2}"]
            elif mode == "terminal_only":
                if j == len(plan)-1:
                    plan[j] = update(plan[j], fresh, "candidate", coef, batch)
            else:
                plan[j] = update(plan[j], fresh, mode, coef, batch)
    return plan[0]


def run(panel, out):
    data = np.load(DATA/f"{panel}.npz", allow_pickle=True)
    raw, ids, times = data["x"], data["groups"].astype(str), data["times"]
    assert np.all(np.diff(times) == 24) and len(np.unique(ids)) == len(ids)
    for i, test in enumerate(folds(ids, min(5, len(ids)//2))):
        tr = np.setdiff1d(np.arange(len(ids)), test)
        train = raw[tr]
        # Reduce over one block of genes at a time to bound peak memory.
        var = np.concatenate([np.var(train[:, :, j:j+1024], axis=(0, 1), dtype="float64")
                              for j in range(0, raw.shape[2], 1024)])
        ix = np.argsort(-var, kind="stable")[:64]
        train = train[:, :, ix].astype("float64")
        test_x = raw[test][:, :, ix].astype("float64")
        assert np.isfinite(train).all() and np.isfinite(test_x).all()
        configs, inner = select_base(train, ids[tr])
        base = Forecaster(train, configs)
        coef = calibrate(train, configs, inner)
        np.savez_compressed(out/f"{panel}-{i}-fit.npz", **coef, train=ids[tr],
                            genes=data["genes"][ix].astype(str), configs=json.dumps(configs))
        for h in (2, 3):
            source, phase = origin_rows(test_x, h)
            predictions = {m: rollout(base, source, phase, h, len(test), m, coef) for m in MODES}
            # Completion of all forward calls precedes access to their labels.
            truth = test_x[:, h:].reshape(source.shape)
            np.savez_compressed(out/f"{panel}-{i}-{h}.npz", **predictions, truth=truth,
                                ids=np.repeat(ids[test], test_x.shape[1]-h), phase=phase)


def score(out):
    result = {}
    for panel in PANELS:
        result[panel] = {}
        for h in (2, 3):
            losses = {m: {} for m in MODES}
            for p in sorted(out.glob(f"{panel}-*-{h}.npz")):
                with np.load(p) as data:
                    for m in MODES:
                        for uid in np.unique(data["ids"]):
                            ix = data["ids"] == uid
                            assert uid not in losses[m]
                            losses[m][uid] = float(np.mean((data[m][ix]-data["truth"][ix])**2))
            if not losses["candidate"]:
                continue
            result[panel][24*h] = {m: {"rmse": float(np.sqrt(np.mean(list(vals.values())))),
                "wins_over_method": sum(losses["candidate"][uid] < v for uid, v in vals.items()),
                "n": len(vals), "source_mse": vals} for m, vals in losses.items()}
    (out/"summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.score_only:
        for name in PANELS:
            run(name, args.out)
            print(name, flush=True)
    score(args.out)
