"""Forecast staged population snapshots from component proportions and RNA masses."""
import argparse
import json
from pathlib import Path

import numpy as np


PANELS = Path("/root/autodl-tmp/lcw_ema_ablation_20261204.QzePYI/data")
RAW = Path("/root/autodl-tmp/latentcellworld_phase4_r2_20261130/continuation")
STUDIES = {"cuomo": ("cuomo", ["day0", "day1", "day2"]), "jerber": ("jerber_cp10k", ["D11", "D30", "D52"])}
GRID = (.03, .3, 3.)


def load(study):
    folder, days = STUDIES[study]
    panel = dict(np.load(PANELS / (study + ".npz")))
    path = RAW / folder
    genes, donor, culture, day = [np.load(path / (k + ".npy")) for k in ("genes", "donor", "group", "stage")]
    x = np.load(path / "x.npy", mmap_mode="r")
    cols = [np.flatnonzero(genes == g).item() for g in panel["genes"]]
    rows = {}
    for i, (d, c, s) in enumerate(zip(donor, culture, day)):
        rows.setdefault((d, c, s), []).append(i)
    cells = []
    for d, c in zip(panel["donor"], panel["culture"]):
        seq = []
        for s in days:
            v = np.ascontiguousarray(x[np.ix_(rows[d, c, s], cols)], dtype="f4")
            if study == "cuomo":
                v *= np.log(2.)
            seq.append(v)
        cells.append(seq)
    for i, seq in enumerate(cells):
        for t, v in enumerate(seq):
            np.testing.assert_allclose(v.mean(0, dtype="f8"), panel["full"][i, t], rtol=2e-6, atol=1e-6)
    return panel, cells


def weights(groups):
    counts = {g: np.sum(groups == g) for g in set(groups)}
    w = np.array([1 / counts[g] for g in groups])
    return w / w.sum()


def avg(w, x):
    return np.tensordot(w, x, 1)


def distances(x, centers):
    return np.maximum((x * x).sum(1)[:, None] + (centers * centers).sum(1) - 2 * x @ centers.T, 0.)


def kmeans(x, rng):
    best = np.inf
    for _ in range(8):
        centers = [x[rng.integers(len(x))]]
        while len(centers) < 3:
            near = distances(x, np.array(centers)).min(1)
            centers.append(x[rng.choice(len(x), p=near / near.sum())])
        centers = np.array(centers)
        for _ in range(150):
            assignment = distances(x, centers).argmin(1)
            updated = np.stack([x[assignment == k].mean(0) if (assignment == k).any() else centers[k] for k in range(3)])
            change = np.abs(updated - centers).max()
            centers = updated
            if change < .00001:
                break
        cost = distances(x, centers).min(1).sum()
        if cost < best:
            best, selected = cost, centers
    return selected


def partition(cells, train, groups, seed):
    rng = np.random.default_rng(seed)
    sample = np.concatenate([block[rng.choice(len(block), 20, replace=len(block) < 20)]
                             for i in train for block in cells[i]])
    m = sample.mean(0)
    s = np.maximum(sample.std(0), .20)
    scaled = np.asarray((sample - m) / s, dtype="f8")
    pm = scaled.mean(0)
    _, _, vectors = np.linalg.svd(scaled - pm, full_matrices=False)
    pc = np.ascontiguousarray(vectors[:8])
    anchors = kmeans((scaled - pm) @ pc.T, rng)
    n_genes = len(m)
    mass = np.zeros((len(cells), 3, 3, n_genes + 1))
    for i, seq in enumerate(cells):
        for t, v in enumerate(seq):
            assignment = distances(((v - m) / s - pm) @ pc.T, anchors).argmin(1)
            for k in range(3):
                z = v[assignment == k]
                mass[i, t, k, 0] = len(z) / len(v)
                mass[i, t, k, 1:] = z.sum(0, dtype="f8") / len(v)
    w = weights(groups[train])
    ref = avg(w, mass[train])
    ref = ref[..., 1:] / np.maximum(ref[..., :1], 1e-10)
    state = mass.copy()
    state[..., 1:] -= mass[..., :1] * ref
    return state, ref, (m, s, pc, pm, anchors)


def decode(x, ref):
    return (x[..., 1:] + x[..., :1] * ref).sum(-2)


def simplex(x):
    x = np.asarray(x)
    v = np.sort(x, axis=1)[:, ::-1]
    c = v.cumsum(1) - 1.
    k = (v - c / np.arange(1, x.shape[1] + 1) > 0).sum(1) - 1
    return np.maximum(x - (c[np.arange(len(x)), k] / (k + 1))[:, None], 0.)


def repair(x, ref):
    # Constrain the distribution while preserving each predicted unconditional RNA mass.
    x = x.copy()
    p = simplex(x[:, :, 0])
    x[..., 1:] += (x[:, :, 0] - p)[:, :, None] * ref
    x[:, :, 0] = p
    return x


def route(x, y, r0, r1, w):
    p, q = x[:, :, 0], y[:, :, 0]
    a, b = avg(w, p), avg(w, q)
    d = np.mean((r0[:, None] - r1[None]) ** 2, axis=2)
    prior = np.exp(-d / max(np.median(d) * .45, 1e-8)) + 1e-10
    for _ in range(120):
        prior *= (a / np.maximum(prior.sum(1), 1e-16))[:, None]
        prior *= (b / np.maximum(prior.sum(0), 1e-16))[None, :]
    prior = simplex(prior / np.maximum(a[:, None], 1e-16))
    gram = (p * w[:, None]).T @ p
    cross = (p * w[:, None]).T @ q
    reg = .03
    t = prior
    eta = 1 / (np.linalg.norm(gram, 2) + reg)
    for _ in range(160):
        t = simplex(t - eta * (gram @ t - cross + reg * (t - prior)))
    return t


def feature(x, ref, mean_only=False):
    blocks = [decode(x, ref)]
    if not mean_only:
        blocks += [x[..., 0], x[..., 1:].reshape(len(x), -1)]
    return blocks


def normalized(train, query, w):
    train_parts, test_parts = [], []
    for a, b in zip(train, query):
        center = avg(w, a)
        scale = np.sqrt(avg(w, ((a - center) ** 2).sum(1))) + 1e-5
        train_parts.append((a - center) / scale)
        test_parts.append((b - center) / scale)
    return np.concatenate(train_parts, 1), np.concatenate(test_parts, 1)


def kernel(a, b, kind):
    if kind == "linear":
        return a @ b.T
    d = np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * a @ b.T, 0.)
    return np.exp(-d / 2.)


class Ridge:
    def __init__(self, blocks, y, w, lam, kind):
        self.blocks, self.w, self.kind = blocks, w, kind
        self.features, _ = normalized(blocks, blocks, w)
        self.mean = avg(w, y)
        self.shape = y.shape[1:]
        gram = kernel(self.features, self.features, kind)
        self.coef = np.linalg.solve(gram + np.diag(lam / (len(w) * w)), (y - self.mean).reshape(len(y), -1))

    def __call__(self, query):
        _, f = normalized(self.blocks, query, self.w)
        return self.mean + (kernel(f, self.features, self.kind) @ self.coef).reshape((len(f), *self.shape))


class Transfer:
    def __init__(self, x, y, r0, r1, w, gain, lam, kind, routing="learn"):
        self.r0, self.r1, self.xm, self.ym = r0, r1, avg(w, x), avg(w, y)
        self.t = route(x, y, r0, r1, w)
        if routing == "identity":
            self.t = np.eye(len(self.t))
        if routing == "permuted":
            self.t = np.roll(self.t, 1, axis=0)
        delta = self.move(x - self.xm)
        cov = avg(w, delta[..., 1:] * (y - self.ym)[..., 1:])
        var = avg(w, delta[..., 1:] ** 2)
        self.gain = np.clip(cov / (var + gain * np.mean(var, axis=0) + .00001), -2., 2.)
        self.head = Ridge(feature(x, r0), y - self.prior(x), w, lam, kind)

    def move(self, x):
        return np.einsum("ij,nig->njg", self.t, x)

    def prior(self, x):
        d = self.move(x - self.xm)
        d[..., 1:] *= self.gain
        return self.ym + d

    def __call__(self, x):
        return repair(self.prior(x) + self.head(feature(x, self.r0)), self.r1)


def score(pred, truth, groups):
    return float(np.mean([np.sqrt(np.mean((pred[groups == g] - truth[groups == g]) ** 2)) for g in np.unique(groups)]))


def ordinary(train, y, r0, w, lam, kind, mode, middle=None):
    def feat(x):
        if mode == "mass":
            mass = x[..., 1:] + x[..., :1] * r0
            return [decode(x, r0), x[..., 0], mass.reshape(len(x), -1)]
        if mode == "centered":
            return [x[..., 0], x[..., 1:].reshape(len(x), -1)]
        return feature(x, r0, mean_only=mode == "mean")
    if mode == "priv":
        bridge = Ridge(feat(train), middle, w, .3, "linear")
        def inputs(x):
            mid = bridge(feat(x))
            return feat(x) + [mid.reshape(len(x), -1)]
    else:
        inputs = feat
    fit = Ridge(inputs(train), y, w, lam, kind)
    return lambda q: fit(inputs(q))


def main(study, out):
    panel, cells = load(study)
    g, donors, truth = (panel[k] for k in ("culture", "donor", "full"))
    out.mkdir(parents=True, exist_ok=True)
    records = {"study":study, "cells":int(panel["counts"].sum()), "histories":len(cells),
               "donors":len(set(donors)), "cultures":len(set(g)), "days":STUDIES[study][1], "groups":{}, "folds":[]}
    for f in range(5):
        tr, va, te = [panel[f"{k}_{f}"] for k in ("train", "val", "test")]
        for labels in (g, donors):
            assert all(not (set(labels[a]) & set(labels[b])) for a,b in ((tr,va),(tr,te),(va,te)))
        states, ref, clustering = partition(cells, tr, g, 2403 + f)
        np.testing.assert_allclose(decode(states, ref), truth, atol=2e-6)
        x, y, z = states[tr].transpose(1, 0, 2, 3)
        w = weights(g[tr])
        predictors = {}
        def consider(name, params, fn):
            pred = fn(states[va, 0])
            v = score(decode(pred, ref[2]), truth[va, 2], g[va])
            if name not in predictors or v < predictors[name][0]:
                predictors[name] = (v, params, fn)
        for lam in GRID:
            for kind in ("linear", "rbf"):
                for gain in (.1, 1., 10.):
                    param = (gain, lam, kind)
                    a = Transfer(x, y, *ref[:2], w, *param)
                    b = Transfer(y, z, *ref[1:], w, *param)
                    consider("composed", param, lambda q,a=a,b=b: b(a(q)))
                    d = Transfer(x, z, ref[0], ref[2], w, *param)
                    consider("structured_direct", param, d)
                for mode in ("full", "mass", "priv", "centered", "mean"):
                    d = ordinary(x, z, ref[0], w, lam, kind, mode, y)
                    fun = lambda q,d=d: repair(d(q), ref[2])
                    if mode != "centered":
                        consider("mean_direct" if mode == "mean" else "direct", (lam, kind, mode), fun)
                    if mode == "priv":
                        continue
                    a = ordinary(x, y, ref[0], w, lam, kind, mode)
                    b = ordinary(y, z, ref[1], w, lam, kind, mode)
                    consider("mean_steps" if mode=="mean" else "ordinary_steps", (lam, kind, mode),
                             lambda q,a=a,b=b: repair(b(repair(a(q), ref[1])), ref[2]))
        init = states[te, 0]
        val, param, _ = predictors["composed"]
        a = Transfer(x, y, *ref[:2], w, *param)
        b = Transfer(y, z, *ref[1:], w, *param)
        mid = a(init)
        # Move the origin to the middle reference, retaining origin-specific deviations.
        base = repair(avg(w, y) + init - avg(w, x), ref[1])
        inc = mid - base
        perm = np.arange(len(te))
        for group in set(g[te]):
            ix = np.flatnonzero(g[te] == group)
            perm[ix] = np.roll(ix, 1)
        ends = {key: vals[2](init) for key, vals in predictors.items()}
        ends["skip"] = b(base)
        ends["swap"] = b(repair(base + inc[perm], ref[1]))
        no_comp, no_rna = mid.copy(), mid.copy()
        no_comp[..., 0] = base[..., 0]
        no_rna[..., 1:] = base[..., 1:]
        ends["skip_composition"] = b(no_comp)
        ends["skip_within_expression"] = b(no_rna)
        ends["measured_restart"] = b(states[te, 1])
        for mode in ("identity", "permuted"):
            fixed_a = Transfer(x, y, *ref[:2], w, *param, routing=mode)
            fixed_b = Transfer(y, z, *ref[1:], w, *param, routing=mode)
            ends["route_" + mode] = fixed_b(fixed_a(init))
        ends["training_mean"] = np.broadcast_to(avg(w, z), (len(te), *z.shape[1:]))
        pred = {key: decode(v, ref[2]) for key, v in ends.items()}
        fold = dict(fold=f, groups=list(map(str, sorted(set(g[te])))), train=len(tr), validation=len(va),
                    train_groups=len(set(g[tr])), validation_groups=len(set(g[va])), test=len(te),
                    selected={k: {"params": v[1], "validation":v[0]} for k,v in predictors.items()})
        records["folds"].append(fold)
        for group in sorted(set(g[te])):
            mask = g[te] == group
            entry = {k:score(v[mask],truth[te, 2][mask],g[te][mask]) for k,v in pred.items()}
            for label, candidate, honest in (("mid", mid, states[te, 1]), ("base", base, states[te, 1]),
                                             ("end", ends["composed"], states[te, 2])):
                entry[label+"_composition_mae"] = float(np.abs(candidate[mask, :, 0] - honest[mask, :, 0]).mean())
                entry[label+"_residual_rmse"] = float(np.mean((candidate[mask, :, 1:] - honest[mask, :, 1:])**2)**.5)
            records["groups"][str(group)] = entry
        fitstate = {name: arr for name,arr in zip(("mean","scale","pc","pc_mean","anchors"), clustering)}
        np.savez_compressed(out / f"{study}-{f}.npz", train=tr, valid=va, test=te, culture=g[te],
                            donor=donors[te], ref=ref, state=states, midpoint=mid, base=base,
                            swap=perm, route0=a.t, route1=b.t, gain0=a.gain, gain1=b.gain,
                            **{"end_"+k:v for k,v in ends.items()}, **fitstate)
        print(study, f, "completed", flush=True)
    records["scores"] = {k:float(np.mean([row[k] for row in records["groups"].values()]))
                         for k in next(iter(records["groups"].values()))}
    (out / (study + ".json")).write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("studies", nargs="*", default=list(STUDIES))
    args = parser.parse_args()
    for study in args.studies:
        main(study, args.out)
