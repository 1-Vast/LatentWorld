"""Fit and attribute finite-horizon marker-occupancy forecasts on real SAG switches."""

import argparse
import csv
from hashlib import md5, sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares


NAMES = ("Olig2", "Nkx2.2", "Pax6", "Sox2")
TOKENS = ("gOlig2", "Nkx22", "Pax6", "Sox2")
DAYS = ("22Oct", "5Nov")
ROUTES = ((0, 0), (0, 1), (1, 0), (1, 1))
TAUS = (0., 0.25, 0.5, 1., 2., 4.)


def samples(source):
    registration = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    entries = {}
    receipt = {}
    pattern = r"export_DiffCom(22Oct|5Nov)_D([3-6])_([\d-]+)_([AB])_\d+_NeuralProg.csv"
    for record in registration["files"]:
        path = source / record["name"]
        raw = path.read_bytes()
        assert len(raw) == record["size"] and md5(raw).hexdigest() == record["md5"]
        day, stage, current, replicate = re.fullmatch(pattern, path.name).groups()
        signals = tuple(int(s) // 500 for s in current.split("-"))
        # The constant routes have a single author column.
        if int(stage) >= 5 and len(signals) == 1:
            signals *= 2
        lines = iter(csv.reader(raw.decode("utf-8-sig").splitlines()))
        header = next(lines)
        index = [next(i for i, v in enumerate(header) if token in v) for token in TOKENS]
        markers = np.array([[float(row[i]) for i in index] for row in lines if row], dtype=float)
        assert np.isfinite(markers).all() and len(markers) >= 250
        entries[day, int(stage), signals, replicate] = markers
        receipt[path.name] = dict(cells=len(markers), file=record["id"], sha256=sha256(raw).hexdigest())
    assert len(entries) == 44
    for day in DAYS:
        for rep in "AB":
            assert (day, 3, (0,), rep) in entries
            for old in (0, 1):
                assert (day, 4, (old,), rep) in entries
            for t in (5, 6):
                assert all((day, t, r, rep) in entries for r in ROUTES)
    return entries, receipt


def gate(data, source_day):
    train = [v for (day, t, r, _), v in data.items() if day == source_day and t >= 4 and len(set(r)) == 1]
    main = np.median(np.stack([np.median(v[:, :2], axis=0) for v in train]), axis=0)
    early = [v[np.all(v[:, :2] <= main, axis=1), 2:] for v in train]
    threshold = np.median(np.stack([np.median(v, axis=0) for v in early if len(v) >= 12]), axis=0)
    return main, threshold


def encode(data, gate_main, split_threshold, split):
    hist = {}
    for key, markers in data.items():
        hi = markers[:, :2] > gate_main
        labels = hi[:, 0].astype(int) + 2 * hi[:, 1].astype(int)
        if split is not None:
            clone = (labels == 0) & (markers[:, split] > split_threshold[split-2])
            labels[clone] = 4
        counts = np.bincount(labels, minlength=4 if split is None else 5)
        hist[key] = counts / counts.sum()
    return hist


def collapse(p):
    result = np.array(p[..., :4], copy=True)
    if p.shape[-1] == 5:
        result[..., 0] += p[..., 4]
    return result


def get(hist, day, step, protocol, rep):
    return hist[day, step, (0,) if step == 3 else protocol[:1] if step == 4 else protocol, rep]


def fit_generator(hist, day, routes, branch_weight=0.):
    n = next(iter(hist.values())).size
    rows = []
    for r in routes:
        for rep in "AB":
            for t in (3, 4, 5):
                if t == 3 and r[0] != r[1]:
                    continue
                x, y = (get(hist, day, t+j, r, rep) for j in (0, 1))
                a = r[0] if t == 3 else r[1]
                rows.append((x, y, a))
    x, y, act = map(np.array, zip(*rows))
    off = ~np.eye(n, dtype=bool)

    def form(z):
        Q = np.zeros((2, n, n))
        Q[:, off] = np.exp(z.reshape(2, -1))
        Q -= np.eye(n) * Q.sum(2)[..., None]
        return Q

    init = np.full(2 * n * (n-1), np.log(0.1))
    w = np.array([0.5 / np.count_nonzero(act == a) for a in act])
    branches = []
    if branch_weight:
        for a, b in routes:
            if a == b:
                continue
            for rep in "AB":
                start = get(hist, day, 3, (a, b), rep)
                delta = np.stack([get(hist, day, t, (a, b), rep) -
                                  get(hist, day, t, (a, a), rep) for t in (5, 6)])
                branches.append((start, a, b, delta))
        assert branches

    def objective(u):
        Q = form(u)
        M = np.stack([expm(q) for q in Q])
        pred = np.einsum("ni,nij->nj", x, M[act])
        terms = [(np.sqrt(w)[:, None] * (pred - y)).ravel(), 0.04 * (u - init)]
        for start, a, b, delta in branches:
            cut = start @ M[a]
            ma, mb = M[a], M[b]
            contrast = np.stack([cut @ (mb - ma), cut @ (mb @ mb - ma @ ma)])
            terms.append(np.sqrt(branch_weight / (2 * len(branches))) * (contrast - delta).ravel())
        return np.concatenate(terms)

    opt = least_squares(objective, init, bounds=(-9, 2), max_nfev=80)
    assert opt.success, opt.message
    return form(opt.x)


def elapsed(p, previous, action, Q, tau=0., step=1., n=16):
    if tau == 0 or action == previous:
        return p @ expm(step * Q[action]), float(action)
    dt = step / n
    z = p.copy()
    for event in (np.arange(n) + 0.5) * dt:
        memory = action + (previous - action) * np.exp(-event / tau)
        z = z @ expm(dt * ((1 - memory) * Q[0] + memory * Q[1]))
    return z, action + (previous - action) * np.exp(-step / tau)


def futures(p, r, Q, tau):
    before, after = r
    z1, m1 = elapsed(p, before, after, Q, tau)
    z2, _ = elapsed(z1, m1, after, Q, tau)
    return np.stack([z1, z2])


def select_tau(hist, day, routes, Q):
    known = [r for r in routes if r[0] != r[1]]
    assert known
    losses = []
    for tau in TAUS:
        terms = []
        for r in known:
            for rep in "AB":
                cut = elapsed(get(hist, day, 3, r, rep), r[0], r[0], Q)[0]
                target = np.stack([get(hist, day, t, r, rep) for t in (5, 6)])
                terms.append(np.mean((futures(cut, r, Q, tau) - target)**2))
        losses.append(float(np.mean(terms)))
    return TAUS[int(np.argmin(losses))], losses


def direct(hist, day, routes, target_day, target_route, rep, observed):
    def row(p, r):
        a, b = r
        return np.r_[p, a, b, (a-b)*p]

    stage = 4 if observed else 3
    xs = np.stack([row(get(hist, day, stage, r, q), r) for r in routes for q in "AB"])
    ys = np.stack([np.r_[get(hist, day, 5, r, q), get(hist, day, 6, r, q)] for r in routes for q in "AB"])
    mx, my = xs.mean(0), ys.mean(0)
    base = xs - mx
    coeff = np.linalg.solve(base.T @ base + .08 * np.eye(xs.shape[1]), base.T @ (ys-my))
    pred = ((row(get(hist, target_day, stage, target_route, rep), target_route)-mx) @ coeff + my).reshape(2, 4)
    pred = np.maximum(pred, 1e-10)
    return pred/pred.sum(1, keepdims=True)


def name(r):
    return "".join(str(v) for v in r)


def analyze(data, out):
    report = {}
    for held in DAYS:
        train = next(d for d in DAYS if d != held)
        gate_main, gate_split = gate(data, train)
        encoded = {"coarse": encode(data, gate_main, gate_split, None),
                   "Pax6": encode(data, gate_main, gate_split, 2),
                   "Sox2": encode(data, gate_main, gate_split, 3)}
        summary = {}
        arrays = {"primary_gates": gate_main, "split_gates": gate_split}
        for remove in (None, (0, 1), (1, 0)):
            tag = "whole_day" if remove is None else "also_hidden_" + name(remove)
            train_routes = [r for r in ROUTES if r != remove]
            coarse = encoded["coarse"]
            fixed = fit_generator(coarse, train, ((0, 0), (1, 1)))
            tau, sensitivity = select_tau(coarse, train, train_routes, fixed)
            fits = {kind: fit_generator(x, train, train_routes) for kind, x in encoded.items()}
            fits["coarse_branch"] = fit_generator(coarse, train, train_routes, branch_weight=0.5)
            variants = {**encoded, "coarse_branch": coarse}
            for first in (0, 1):
                for rep in "AB":
                    route = (first, first)
                    for kind, x in variants.items():
                        start = get(x, held, 3, route, rep)
                        arrays[f"{tag}_{kind}_{first}{rep}_cut"] = elapsed(start, first, first, fits[kind])[0]
                    start = get(coarse, held, 3, route, rep)
                    arrays[f"{tag}_constant_cut_{first}{rep}"] = elapsed(start, first, first, fixed)[0]
            prediction = {}
            truth = {}
            for r in ROUTES:
                truth[r] = np.stack([[get(coarse, held, t, r, rep) for t in (5, 6)] for rep in "AB"])
                for rep in "AB":
                    values = {}
                    for kind, x in variants.items():
                        Q = fits[kind]
                        cut = arrays[f"{tag}_{kind}_{r[0]}{rep}_cut"]
                        values[kind] = collapse(futures(cut.copy(), r, Q, 0.))
                        values[kind+"_measured"] = collapse(futures(get(x, held, 4, r, rep), r, Q, 0.))
                        arrays[tag+"_"+kind+"_q"] = Q
                        if kind in ("coarse", "Pax6"):
                            other = arrays[f"{tag}_{kind}_{1-r[0]}{rep}_cut"]
                            if kind == "coarse":
                                values["coarse_swap_prefix"] = futures(other, r, Q, 0.)
                            else:
                                swapped = cut.copy()
                                group = cut[[0, 4]].sum()
                                other_group = other[[0, 4]].sum()
                                swapped[[0, 4]] = group * other[[0, 4]] / other_group
                                np.testing.assert_allclose(collapse(swapped), collapse(cut), atol=1e-12)
                                values["Pax6_swap_substate"] = collapse(futures(swapped, r, Q, 0.))
                    cut = arrays[f"{tag}_constant_cut_{r[0]}{rep}"]
                    values["constant_only"] = futures(cut.copy(), r, fixed, 0.)
                    values["exposure_memory"] = futures(cut.copy(), r, fixed, tau)
                    values["exposure_memory_measured"] = futures(get(coarse, held, 4, r, rep), r, fixed, tau)
                    values["direct"] = direct(coarse, train, train_routes, held, r, rep, observed=False)
                    values["direct_measured"] = direct(coarse, train, train_routes, held, r, rep, observed=True)
                    values["retain_measured_D4"] = np.broadcast_to(get(coarse, held, 4, r, rep), (2, 4)).copy()
                    for model, z in values.items():
                        np.testing.assert_allclose(z.sum(1), 1, atol=1e-10)
                        assert z.min() >= -1e-10
                        prediction.setdefault(r, {}).setdefault(model, []).append(z)
            arrays[tag+"_constant_q"] = fixed
            arrays[tag+"_tau"] = tau
            relevant = ((0, 1), (1, 0)) if remove is None else (remove,)
            score = {name(r): {} for r in relevant}
            for r in ROUTES:
                n = name(r)
                arrays[tag+"_"+n+"_truth"] = truth[r]
                for model, forecasts in prediction[r].items():
                    p = np.array(forecasts)
                    arrays[tag+"_"+n+"_"+model] = p
                    if r not in relevant:
                        continue
                    baseline = (r[0], r[0])
                    delta = truth[r] - truth[baseline]
                    predicted_delta = p - np.array(prediction[baseline][model])
                    f = p-truth[r]
                    slope = f[:, 1]-f[:, 0]
                    score[n][model] = dict(branch=np.sqrt(np.mean((predicted_delta-delta)**2, axis=(0,2))).tolist(),
                                           fact=np.sqrt(np.mean(f**2, axis=(0,2))).tolist(),
                                           slope_per_day=float(np.sqrt(np.mean(slope**2))))
            summary[tag] = dict(tau_days=tau, train_tau_mse=sensitivity, by_route=score)
        report[held] = summary
        np.savez_compressed(out / f"{held}.npz", **arrays)
    return report


def main(source, out):
    out.mkdir(parents=True, exist_ok=True)
    data, receipt = samples(source)
    score = analyze(data, out)
    (out/"scores.json").write_text(json.dumps(dict(scores=score, samples=receipt),
                                              indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    main(**vars(parser.parse_args()))
