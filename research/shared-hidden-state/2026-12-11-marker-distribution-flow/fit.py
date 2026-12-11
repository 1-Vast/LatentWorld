"""Matched continuous-time flow objectives on protected physical marker samples."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch


GENES = ("TBX6", "BRA", "CDX2", "SOX2", "SOX1")
WIDTH = len(GENES)
HORIZONS = (.5, 1.)
CONT = "CHIR 2-5"
POINTS = (.5, 1., 1.5, 2.)
N_PARTICLES = 192
MODELS = (("endpoint", False), ("endpoint", True), ("matched", False),
          ("matched", True), ("independent", False), ("paired", False))
PROBES = np.linspace(.025, .975, 39)
INPUT_SHA = {
    "df_meta.csv": "16fce674f6481b4e715ae6830cb47f377a7c34686149e02bf53aeec75bdb7ba3",
    "df_main.csv": "9a6563a71663f61afd788abfd3dce7bb51bf65ab1dd41ce7e225a36b9e6d2d35",
}


def split_name(age):
    return f"CHIR 2-{2 + age:g}"


def read_data(root):
    for name, digest in INPUT_SHA.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    paths = defaultdict(dict)
    plans = {}
    with (root / "df_meta.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["condition"]
            paths[name][float(row["timepoint"]) - 2.] = row["filename"]
            flags = tuple((float(row[m + "_start"]) - 2., float(row[m + "_end"]) - 2.)
                          for m in ("chir", "fgf", "pd"))
            assert name not in plans or plans[name] == flags
            plans[name] = flags
    samples = defaultdict(list)
    with (root / "df_main.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            samples[row["filename"]].append([float(row[g]) for g in GENES])
    values = {name: np.arcsinh(np.asarray(raw)) for name, raw in samples.items()}
    assert len(values) == 41 and len(paths) == 11
    assert sum(map(len, paths.values())) == 77
    assert all(x.shape == (7200, WIDTH) and np.isfinite(x).all() for x in values.values())
    return values, dict(paths), plans


def action(plan, age):
    return tuple(int(a <= age < b) for a, b in plan)


def training_edges(paths, plans, banned, files):
    edges = {}
    for name, schedule in paths.items():
        if name in banned:
            continue
        for time in sorted(schedule)[:-1]:
            first, last = schedule[time], schedule[time + .5]
            if first in files or last in files:
                continue
            treatment = action(plans[name], time + .25)
            pair = (first, last)
            assert pair not in edges or edges[pair] == treatment
            edges[pair] = treatment
    return [(a, b, c) for (a, b), c in sorted(edges.items())]


def protected_edges(paths, plans, condition, age):
    trimmed = set(condition)
    blocked = {paths[k][t] for k in condition for t in paths[k] if t > age}
    blocked.update(paths[k][age] for k in condition)
    if len(condition) == 1:
        blocked.update(paths[CONT][age + h] for h in HORIZONS)
    edges = training_edges(paths, plans, trimmed, blocked)
    sample_order = sorted({a for x, y, _ in edges for a in (x, y)})
    assert len(edges) > 10 and blocked.isdisjoint(sample_order)
    return edges, sample_order, blocked


def sampled(values, names):
    rng = np.random.default_rng(4317)
    return {name: values[name][rng.choice(len(values[name]), N_PARTICLES, replace=False)] for name in names}


def directions(seed, count, include_markers):
    z = np.random.default_rng(seed).normal(size=(count, WIDTH))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return np.column_stack([np.eye(WIDTH), z.T]) if include_markers else z.T


class AffineFields(torch.nn.Module):
    def __init__(self, direction, feedback):
        super().__init__()
        self.raw = torch.nn.Parameter(torch.zeros(4, WIDTH, WIDTH))
        self.b = torch.nn.Parameter(torch.zeros(4, WIDTH))
        self.gain = torch.nn.Parameter(torch.zeros(4), requires_grad=feedback)
        self.axis = torch.outer(direction, direction)

    def fields(self, treatment):
        m = torch.einsum("ei,ijk->ejk", treatment, self.raw)
        skew = (m - m.transpose(1, 2)) / 2
        sym = (m + m.transpose(1, 2)) / 2
        a = 3. * skew / torch.sqrt(1 + skew.square().sum((1, 2), keepdims=True))
        a = a + 1.5 * sym / torch.sqrt(1 + sym.square().sum((1, 2), keepdims=True))
        c = treatment @ self.b
        g = .8 * torch.tanh(treatment @ self.gain)
        b = g[:, None, None] * self.axis
        return a, b, c


def treatment_tensor(actions):
    return torch.tensor([[1., *a] for a in actions], dtype=torch.get_default_dtype())


def train_model(label, feedback, x, y, actions, axis, display):
    field = AffineFields(torch.tensor(axis), feedback)
    unique = sorted(set(actions))
    lookup = torch.tensor([unique.index(a) for a in actions], dtype=torch.long)
    flags = treatment_tensor(unique)
    tx, ty = torch.tensor(x), torch.tensor(y)
    root_mean = tx.mean(dim=1)
    time = .5
    if label == "endpoint":
        probe = torch.tensor(display)
        target = torch.sort(ty @ probe, dim=1).values
    else:
        rng = np.random.default_rng(245)
        idx = [linear_sum_assignment(cdist(a, b, metric="sqeuclidean"))[1] if label != "independent"
               else rng.permutation(len(b)) for a, b in zip(x, y)]
        target = torch.tensor(np.stack([z[j] for z, j in zip(y, idx)]))
        frac = torch.tensor([.125, .375, .625, .875])[None, :, None, None]
        bridge = tx[:, None] + frac * (target - tx)[:, None]
        path_mean = bridge.mean(dim=2, keepdim=True)

    def error():
        a, b, c = field.fields(flags)
        if label in ("endpoint", "paired"):
            mean_mass = torch.cat([root_mean, torch.ones(len(tx), 1)], dim=1)
            block = torch.cat([a + b, c[:, None, :]], dim=1)
            aug = torch.nn.functional.pad(block, (0, 1))
            means = (mean_mass[:, None, :] @ torch.matrix_exp(time * aug[lookup])).squeeze(1)[:, :WIDTH]
            predicted = (tx - root_mean[:, None]) @ torch.matrix_exp(time * a[lookup]) + means[:, None]
            if label == "endpoint":
                predicted = torch.sort(predicted @ probe, dim=1).values
            fit = (predicted - target).square().mean()
        else:
            velocity = (bridge @ a[lookup, None] + path_mean @ b[lookup, None] +
                        c[lookup, None, None, :])
            fit = (time * velocity - (target - tx)[:, None]).square().mean()
        penalty = .002 * (field.raw.square().mean() + field.b.square().mean() + field.gain.square().mean())
        return fit + penalty

    initial = float(error().detach())
    solver = torch.optim.LBFGS(field.parameters(), lr=1., max_iter=180, history_size=25,
                             tolerance_grad=1e-7, tolerance_change=5e-10, line_search_fn="strong_wolfe")

    def closure():
        solver.zero_grad()
        val = error()
        val.backward()
        return val

    solver.step(closure)
    fit = float(error().detach())
    assert np.isfinite(fit) and fit < initial
    combos = [(c, f, p) for c in (0, 1) for f in (0, 1) for p in (0, 1)]
    with torch.no_grad():
        a, b, c = field.fields(treatment_tensor(combos))
    return dict(zip(combos, zip(a.numpy(), b.numpy(), c.numpy()))), {"initial": initial, "fitted": fit}


class Flow:
    def __init__(self, fields):
        self.fields = fields
        self.cache = {}

    def move(self, states, start, end, plan, remove_feedback=False):
        for t in np.arange(start, end, .5):
            flags = action(plan, t + .25)
            key = flags, remove_feedback
            if key not in self.cache:
                a, b, c = self.fields[flags]
                aug = np.zeros((WIDTH + 1, WIDTH + 1))
                aug[:WIDTH, :WIDTH] = a if remove_feedback else a + b
                aug[-1, :WIDTH] = c
                self.cache[key] = expm(.5 * a), expm(.5 * aug)
            spread, mean = self.cache[key]
            center = states.mean(axis=0)
            m = np.r_[center, 1.] @ mean
            states = (states - center) @ spread + m[:WIDTH]
        return states


def quantile(x, proj):
    return np.quantile(x @ proj, PROBES, axis=0).T


def score(pred, truth, root_pred, root_truth):
    residual = (pred[0] - pred[1]) - (truth[0] - truth[1])
    prefix = (root_pred[0] - root_pred[1]) - (root_truth[0] - root_truth[1])
    return {
        "branch": np.sqrt(np.mean(residual**2, axis=(1, 2))).tolist(),
        "fact": np.sqrt(np.mean((pred - truth)**2, axis=(2, 3))).tolist(),
        "branch_change_from_cut": np.sqrt(np.mean((residual - prefix)**2, axis=(1, 2))).tolist(),
        "branch_late_change": float(np.sqrt(np.mean((residual[1] - residual[0])**2))),
        "mean_contrast_approx": np.sqrt(np.mean(residual[:, :WIDTH].mean(axis=2)**2, axis=1)).tolist(),
    }


def direct(visible, paths, plans, roots, age, quantiles):
    keys = []
    for label in paths:
        for t, name in paths[label].items():
            if name in visible:
                keys.append((t, plans[label], name))
    keys = sorted(set(keys))
    labels = [z[2] for z in keys]

    def exposure(t, plan):
        return np.array([max(0., min(t, end) - max(0., start)) for start, end in plan])

    def feature(t, plan):
        length, fg, pd = exposure(t, plan)
        off_age = t - length
        return np.array([t, length, off_age, t**2, off_age**2, length * off_age, fg, pd])

    features = np.array([feature(t, c) for t, c, _ in keys])
    target = np.stack([quantiles[n] for n in labels])
    flatten = target.reshape(len(labels), -1)
    xmean, ymean = features.mean(0), flatten.mean(0)
    x = features - xmean
    w = np.array([1. / Counter(labels)[n] for n in labels])
    coefs = np.linalg.solve(x.T @ (w[:, None] * x) + .25 * np.eye(x.shape[1]), x.T @ (w[:, None] * (flatten - ymean)))

    def ridge(t, name):
        z = (ymean + (feature(t, plans[name]) - xmean) @ coefs).reshape(target.shape[1:])
        return np.sort(z, axis=1)

    def nearest(t, name):
        query = exposure(t, plans[name])
        d = np.array([abs(r - t) + abs(exposure(r, c) - query).sum() for r, c, _ in keys])
        indices = np.flatnonzero(np.isclose(d, d.min()))
        return target[indices].mean(axis=0)

    return {key: (np.array([[method(age + h, name) for h in HORIZONS] for name in roots]),
                  np.array([method(age, name) for name in roots]))
            for key, method in (("direct_nearest", nearest), ("direct_ridge", ridge))}


def fold(data, paths, plans, cut, routes, out):
    banned = routes if routes[1] != CONT else routes[:1]
    edges, names, blocked = protected_edges(paths, plans, banned, cut)
    load = np.concatenate([data[n] for n in names])
    offset, scale = load.mean(axis=0), load.std(axis=0)
    values = {n: (x - offset) / scale for n, x in data.items()}
    means = np.stack([values[n].mean(axis=0) for n in names])
    _, _, vh = np.linalg.svd(means - means.mean(axis=0), full_matrices=False)
    axis = vh[0].copy()
    p_train = directions(73, 8, True)
    p_eval = directions(121, 16, True)
    points = sampled(values, names)
    a, b, flags = zip(*edges)
    x, y = np.stack([points[n] for n in a]), np.stack([points[n] for n in b])
    q_obs = {n: quantile(v, p_eval) for n, v in values.items()}
    starts = [values[paths[k][0]] for k in routes]
    measured = [values[paths[k][cut]] for k in routes]
    split = np.random.default_rng(118).permutation(len(measured[0]))
    observed = [z[split[:len(split)//2]] for z in measured]
    measured_q = np.array([quantile(z[split[len(split)//2:]], p_eval) for z in measured])
    truth = np.array([[q_obs[paths[name][cut + h]] for h in HORIZONS] for name in routes])
    arrays = {"truth_quantiles": truth, "eval_axes": p_eval, "cut_measured_quantiles": measured_q,
              "offset": offset, "scale": scale, "cut": cut, "actions": np.array([plans[n] for n in routes]),
              "train_a": np.asarray(a), "train_b": np.asarray(b), "train_actions": np.asarray(flags),
              "roots": np.stack(starts), "cut_measured_particles": np.stack(observed)}
    scores = {}

    def record(name, preds, root_q):
        scores[name] = score(preds, truth, root_q, measured_q)
        arrays[name + "_quantiles"] = preds
        arrays[name + "_root_quantiles"] = root_q

    optimization = {}
    fork = paths[routes[0]][cut] == paths[routes[1]][cut]
    for label, add in MODELS:
        method = label + ("_feedback" if add else "")
        fields, optimization[method] = train_model(label, add, x, y, list(flags), axis, p_train)
        flow = Flow(fields)
        cut_open = [flow.move(o, 0., cut, plans[name]) for name, o in zip(routes, starts)]
        wrong = cut_open[::-1] if not fork else [
            flow.move(o, 0, 1. if cut == .5 else .5, plans[routes[1]]) for o in starts]
        if not fork:
            zeros = [cut_open[0], cut_open[0]]
        else:
            assert paths[routes[0]][cut] == paths[routes[1]][cut]
            np.testing.assert_allclose(cut_open[0], cut_open[1], atol=1e-12)
        variants = {"open": cut_open, "measured": observed, "skip": starts, "swap": wrong}
        if not fork:
            variants["measured_swap"] = observed[::-1]
            variants["same"] = zeros
        if add:
            variants["feedback_removed"] = cut_open
        arrays[method + "_A"] = np.stack([v[0] for v in fields.values()])
        arrays[method + "_B"] = np.stack([v[1] for v in fields.values()])
        arrays[method + "_c"] = np.stack([v[2] for v in fields.values()])
        for variant, enc in variants.items():
            key = f"{method}_{variant}"
            preds = np.stack([[flow.move(s, cut, cut + h, plans[n], remove_feedback=(variant == "feedback_removed"))
                               for h in HORIZONS] for n, s in zip(routes, enc)])
            q_hat = np.array([[quantile(v, p_eval) for v in arm] for arm in preds])
            root = np.array([quantile(z, p_eval) for z in enc])
            if variant in ("open", "measured"):
                arrays[key + "_particles"] = preds
                arrays[key + "_cached"] = np.stack(enc)
            record(key, q_hat, root)
    references = direct(names, paths, plans, routes, cut, q_obs)
    for key, (value, root_q) in references.items():
        record(key, value, root_q)
    direct_value, direct_root = references["direct_nearest"]
    record("zero", np.broadcast_to(direct_value[1], truth.shape), np.stack([direct_root[1], direct_root[1]]))
    np.savez_compressed(out, **arrays)
    return {"files_protected": sorted(blocked), "training_edges": len(edges), "training_files": names,
            "by_action": {"".join(map(str, a)): v for a, v in sorted(Counter(flags).items())},
            "cut": cut, "routes": routes, "scores": scores, "optimization": optimization}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    data, paths, plans = read_data(args.source)
    all_edges = training_edges(paths, plans, set(), set())
    assert len(all_edges) == 40
    result = {"data_sha256": INPUT_SHA, "physical_samples": len(data), "deduplicated_edges": len(all_edges),
              "folds": {}}
    for t in POINTS:
        label = "cut_" + str(int(t * 24))
        result["folds"][label] = fold(data, paths, plans, t, (split_name(t), CONT), args.out / f"{label}.npz")
        print(label, flush=True)
    result["folds"]["same_age_history"] = fold(data, paths, plans, 2., (split_name(.5), split_name(1.)),
                                                     args.out / "same_age_history.npz")
    result["folds"]["fgf_pd_cut_48"] = fold(data, paths, plans, 2., ("CHIR 2-5 FGF 2-4", "CHIR 2-5 FGF 2-5"),
                                                 args.out / "fgf_pd_cut_48.npz")
    (args.out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
