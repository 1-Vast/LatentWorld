"""Recover a predictive query state from short sibling-arm observations."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from rectangles import PREFIXES, read_assay


RECOVERY = np.array([0., 2., 5., 10.])
DIM = 3


def dataset(workbook):
    mid, final = read_assay(workbook)
    raw = np.array([final[(*p, u, v)][0] / final[(*p, u, v)][1]
                    for p, u, v in product(PREFIXES, (1, 2, 3), (0, 2, 5, 10))])
    raw = raw.reshape(9, 3, 4, 2, 2, 3).transpose(0, 3, 2, 1, 4, 5).reshape(18, 4, 3, 2, 3)
    mean = np.nanmean(raw, axis=-1)
    contrasts = mean[..., 0] - mean[..., 1]
    early = np.stack([mid[key] for key in PREFIXES]).ravel() + 1
    labels = np.array([(t, r, a) for t, r in PREFIXES for a in (0, 1)])
    assert len(labels) == len(early) == len(contrasts)
    return raw, contrasts, early, labels


def features(labels, before=None):
    t, r, a = labels.T
    x = np.column_stack([np.ones(len(t)), t / 3, r / 10, np.sqrt(r / 10), t * r / 30])
    result = np.column_stack([x * (a == 0)[:, None], x * (a == 1)[:, None]])
    return result if before is None else np.column_stack([result, before, before * (a == 0)])


def ridge(x, y, new, penalty=1.):
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .2)
    source = (x - mean) / scale
    baseline = y.mean(axis=0)
    w = np.linalg.solve(source.T @ source + penalty * np.eye(x.shape[1]), source.T @ (y - baseline))
    return baseline + (new - mean) / scale @ w


def generator(x, k, diagonal):
    if diagonal:
        return np.diag(-.001 - x ** 2)
    lower = np.zeros((k, k))
    li = np.tril_indices(k)
    lower[li] = x[:len(li[0])]
    skew = np.zeros((k, k))
    skew[np.triu_indices(k, 1)] = x[len(li[0]):]
    return skew - skew.T - lower @ lower.T - .001 * np.eye(k)


def fit_generator(z, ages, diagonal=False, velocity=False):
    _, n, k = z.shape
    edges = [(a, b) for a, b in combinations(range(n), 2)]

    def loss(x):
        G = generator(x, k, diagonal)
        errors = []
        for a, b in edges:
            span = (ages[b] - ages[a]) / 5
            left, right = z[:, a], z[:, b]
            if velocity:
                # Squared linear-bridge derivative loss via exact three-point quadrature.
                for step, weight in ((0., 1/6), (.5, 2/3), (1., 1/6)):
                    m = (1-step)*left + step*right
                    errors.append(np.sqrt(weight) * (span * m @ G - (right - left)))
            else:
                errors.append(left @ expm(span * G) - right)
        return np.r_[np.concatenate(errors).ravel() / np.sqrt(len(edges) * len(z)), .12 * x]

    start = np.full(k if diagonal else k*k, .13)
    a = least_squares(loss, start, max_nfev=400, ftol=1e-9)
    assert a.success
    return generator(a.x, k, diagonal)


def advance(z, delta, G):
    return z @ expm(delta / 5 * G)


def evaluate(history, raw, before, labels, fit_len, out, holds=(2, 5, 10)):
    output = {}
    for rest in holds:
        hold = labels[:, 1] == rest
        train, test = history[~hold, :fit_len], history[hold]
        train_a, test_a = labels[~hold, -1], labels[hold, -1]
        spec = labels[hold]
        mean = np.stack([train[train_a == a].mean(axis=0) for a in (0, 1)])
        centered = train - mean[train_a]
        observed = test[:, :2] - mean[test_a, :2]
        basis = np.linalg.svd(centered[:, :2].reshape(-1, DIM), full_matrices=False)[2].T
        used_times = RECOVERY[:fit_len]
        wanted = RECOVERY[2:]

        def template(extrapolate):
            extended = []
            for target in wanted:
                idx = min(np.flatnonzero(used_times <= target)[-1], fit_len-1)
                change = mean[test_a, idx].copy()
                if extrapolate and target > used_times[-1]:
                    change += (target - used_times[-1]) / (used_times[-1] - used_times[-2]) * (
                        mean[test_a, -1] - mean[test_a, -2])
                extended.append(change)
            return np.stack(extended, axis=1)

        base = template(False)
        predicted = {"common": base, "common_extrapolate": template(True),
                     "carry_short_residual": base + observed[:, 1, None, :]}
        train_plan, plan = features(labels[~hold]), features(spec)
        train_cut, cut = features(labels[~hold], before[~hold]), features(spec, before[hold])
        shape = observed.shape
        opened = ridge(train_plan, centered[:, :2].reshape(len(train), -1), plan, .4).reshape(shape)
        anchor = ridge(train_cut, centered[:, :2].reshape(len(train), -1), cut, .4).reshape(shape)
        swapped = observed.copy()
        for a in (0, 1):
            members = np.flatnonzero(test_a == a)
            swapped[members] = observed[np.roll(members, 1)]
        archive = {"labels": spec, "early_observed": observed, "early_open": opened, "early_anchor": anchor,
                   "template": base, "observations": test, "wells": raw[hold]}
        for k, family in ((1, "rank1"), (2, "rank2"), (3, "rank3"), (3, "diagonal"), (3, "velocity")):
            E = basis[:, :k]
            G = fit_generator(centered @ E, used_times, family == "diagonal", family == "velocity")
            archive[f"basis_{family}"] = E
            archive[f"generator_{family}"] = G
            for tag, initial in (("open", opened), ("actual_cut", anchor),
                                 ("measured", observed), ("swap", swapped)):
                state = (advance(initial[:, 0] @ E, 2, G) + initial[:, 1] @ E) / 2
                future = np.stack([advance(state, time - 2, G) @ E.T for time in wanted], axis=1)
                predicted[f"{family}_{tag}"] = base + future
                archive[f"state_{family}_{tag}"] = state
            if family == "rank3":
                predicted["rank3_short_only"] = base + np.stack(
                    [advance(observed[:, 0] @ E, t, G) @ E.T for t in wanted], axis=1)
                for probes in (1, 2):
                    reader = E[:probes].T
                    min_norm_state = observed[:, 0, :probes] @ np.linalg.pinv(reader)
                    predicted[f"rank3_{probes}_early"] = base + np.stack(
                        [advance(min_norm_state, t, G) @ E.T for t in wanted], axis=1)
                    null = np.eye(E.shape[1]) - reader @ np.linalg.pinv(reader)
                    archive[f"unseen_direction_{probes}"] = np.array(
                        [np.linalg.norm(null @ expm(t / 5 * G) @ E.T, 2) for t in wanted])
        summary_train = centered[:, :2].reshape(len(train), -1)
        for name, learn, info in (("direct_open", train_plan, plan), ("direct_actual_cut", train_cut, cut),
                                  ("direct_measured", np.c_[train_plan, summary_train],
                                   np.c_[plan, observed.reshape(len(test), -1)]),
                                  ("direct_probes_only", summary_train, observed.reshape(len(test), -1))):
            y = []
            for target in wanted:
                if target <= used_times[-1]:
                    i = int(np.flatnonzero(used_times == target)[0])
                    y.append(ridge(learn, centered[:, i], info))
                else:
                    step = (target - 2) / (used_times[-1] - 2)
                    initial = ridge(learn, centered[:, 1], info)
                    last = ridge(learn, centered[:, -1], info)
                    y.append(initial + step * (last - initial))
            predicted[name] = base + np.stack(y, axis=1)
            if name in ("direct_measured", "direct_probes_only"):
                direct_stable = predicted[name].copy()
                if fit_len == 3:
                    direct_stable[:, 1] = direct_stable[:, 0]
                predicted[f"{name}_persist"] = direct_stable
        archive.update({f"forecast_{name}": val for name, val in predicted.items()})
        np.savez_compressed(out / f"rest{rest}_fit{fit_len}.npz", **archive)
        output[rest] = predicted, test, raw[hold]
    return output


def score(estimate, reality, wells, subset):
    result = {}
    for part in subset:
        p = estimate[:, part]
        y = reality[:, part]
        valid = wells[:, part]
        chose = np.where(abs(p) <= 1e-12, .5, (p > 0).astype(float))
        regret = np.maximum(0, y) - chose * y
        res = p - y
        interaction = res[::2] - res[1::2]
        lo = np.nanmin(valid[..., 0, :], axis=-1) - np.nanmax(valid[..., 1, :], axis=-1)
        hi = np.nanmax(valid[..., 0, :], axis=-1) - np.nanmin(valid[..., 1, :], axis=-1)
        signs = (lo > 0).astype(int) - (hi < 0).astype(int)
        reversal = (signs[::2] * signs[1::2]) == -1
        aligned = (np.sign(p[::2]) == signs[::2]) & (np.sign(p[1::2]) == signs[1::2])
        result[str(int(RECOVERY[part + 2]))] = ({"branch_rmse": float(np.sqrt(np.mean(res ** 2))),
                                              "double_difference_rmse": float(np.sqrt(np.mean(interaction ** 2))),
                                              "action_regret": float(np.mean(regret)),
                                              "reversals": int(reversal.sum()),
                                              "reversal_correct": int((aligned & reversal).sum())},
                                             chose, lo, hi)
    return result


def summarize(data):
    modes = list(data[2][0])
    observed = np.concatenate([t[:, 2:] for _, t, _ in data.values()])
    wells = np.concatenate([w[:, 2:] for _, _, w in data.values()])
    results = {}
    ref = score(np.concatenate([x["direct_measured_persist"] for x, _, _ in data.values()]),
                observed, wells, (0, 1))
    for name in modes:
        merged = np.concatenate([x[name] for x, _, _ in data.values()])
        source = score(merged, observed, wells, (0, 1))
        results[name] = {}
        for day, (s, action, lo, hi) in source.items():
            direction = action - ref[day][1]
            s["gain_vs_measured_direct_bounds"] = [float(np.minimum(direction * lo, direction * hi).mean()),
                                                    float(np.maximum(direction * lo, direction * hi).mean())]
            results[name][day] = s
        results[name]["folds"] = {str(rest): {v: m[0] for v, m in score(
            x[name], t[:, 2:], w[:, 2:], (0, 1)).items()} for rest, (x, t, w) in data.items()}
    return results


def indistinguishable(raw, labels):
    lo = np.nanmin(raw[..., 0, :], axis=-1) - np.nanmax(raw[..., 1, :], axis=-1)
    hi = np.nanmax(raw[..., 0, :], axis=-1) - np.nanmin(raw[..., 1, :], axis=-1)
    hits = []
    for i, j in combinations(range(len(labels)), 2):
        if not np.all(np.maximum(lo[i, :2], lo[j, :2]) <= np.minimum(hi[i, :2], hi[j, :2])):
            continue
        for horizon, u in product((2, 3), range(3)):
            margin = max(min(lo[i, horizon, u], -hi[j, horizon, u]),
                         min(lo[j, horizon, u], -hi[i, horizon, u]))
            if margin > 0:
                hits.append({"histories": labels[[i, j]].tolist(), "exposure": u+1, "recovery": RECOVERY[horizon],
                             "guaranteed_margin_both": float(margin)})
    return hits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("workbook", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    raw, history, before, labels = dataset(args.workbook)
    results = {str(n): summarize(evaluate(history, raw, before, labels, n, args.out)) for n in (3, 4)}
    results["short_interval_collisions"] = indistinguishable(raw, labels)
    (args.out / "scores.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
