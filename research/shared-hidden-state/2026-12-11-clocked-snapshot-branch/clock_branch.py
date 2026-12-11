"""Fit early EKAR snapshots and forecast unobserved later branch distributions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares


B = 4
PRE = 2
EARLY = 2
MIN = 12


def read_dose(path):
    with np.load(path, allow_pickle=False) as f:
        x = f["y"][:, 129:189].reshape(-1, 12, 5).mean(axis=-1)
        plate, well, arm, row = (f[k] for k in ("plate", "well", "arm", "source_row"))
    assert len(np.unique(row)) == len(row)
    return x, plate, well, arm


def histogram(bins):
    return np.bincount(bins, minlength=B) / len(bins)


def panels(inputs, hold):
    series, eligible, pairs = {}, [], []
    for d, (x, plate, well, arm) in enumerate(inputs):
        valid = np.isfinite(x[:, :2]).all(axis=1)
        train = valid & (plate != hold)
        edges = np.quantile(x[train, 1], (.25, .5, .75))
        slope = np.median(x[train, 1] - x[train, 0])
        assert np.all(np.diff(edges) > 0)
        strata = ((x[:, 1] - x[:, 0]) > slope).astype(int)
        for day, unit in np.unique(np.column_stack([plate, well]), axis=0):
            mask = (plate == day) & (well == unit)
            a, = np.unique(arm[mask])
            action = ("continue", "inhibit").index(a)
            for g in (0, 1):
                mask_g = mask & valid & (strata == g)
                is_test = day == hold
                raw = x[mask_g, 1:] if is_test else x[mask_g, 1:1 + PRE + EARLY + 1]
                steps = len(raw.T)
                nobs = np.isfinite(raw).sum(axis=0)
                complete = np.isfinite(raw).all(axis=1)
                eligible.append(dict(dose=d, day=day, well=unit, action=action, stratum=g,
                                     nobs=nobs.tolist(), complete=int(complete.sum())))
                assert min(nobs) >= MIN, (day, unit, d, g, nobs)
                z = np.searchsorted(edges, raw, side="right")
                p = np.array([histogram(z[np.isfinite(raw[:, t]), t]) for t in range(steps)])
                key = (d, day, action, g, unit)
                series[key] = (p, np.array([histogram(col) for col in z[complete].T]))
                if not is_test:
                    for t in range(PRE + EARLY):
                        present = np.isfinite(raw[:, t:t+2]).all(axis=1)
                        count = np.zeros((B, B))
                        np.add.at(count, (z[present, t], z[present, t+1]), 1)
                        pairs.append((key, action if t >= PRE else 0, count / count.sum()))
    return series, eligible, pairs


def groups(series, hold):
    avg = {}
    for (d, day, arm, g, unit), vals in series.items():
        avg.setdefault((d, day, arm, g), []).append(vals)
    train, test = [], []
    for d, day, _, g in sorted({(d, day, 0, g) for d, day, _, g in avg}):
        arms = [avg[(d, day, a, g)] for a in (0, 1)]
        item = (d, day, g, *np.mean(arms[0], axis=0), *np.mean(arms[1], axis=0))
        (test if day == hold else train).append(item)
    return train, test


def transition(theta, dense):
    mask = ~np.eye(B, dtype=bool)
    if not dense:
        mask &= abs(np.arange(B)[:, None] - np.arange(B)) == 1
    q = np.zeros((2, 2, B, B))
    q[:, :, mask] = np.exp(theta.reshape(2, 2, -1))
    q -= np.eye(B) * q.sum(axis=-1)[..., None]
    return q, np.stack([expm(a * .5) for a in q.reshape(-1, B, B)]).reshape(q.shape)


def trajectory(s, k, hmax):
    states = [s]
    for _ in range(hmax):
        states.append(states[-1] @ k)
    return np.array(states)


def predict(p0, k, condition, mid=None, hmax=8):
    if mid is None:
        mid = p0 @ k[condition, 0] @ k[condition, 0]
    return np.array([trajectory(mid, k[condition, a], hmax) for a in (0, 1)])


def cdf(p):
    return p.cumsum(axis=-1)[..., :-1]


def branch(p):
    return cdf(p[1] - p[0])


def fit(train, dense, branch_weight):
    anchor = np.log(.45)
    n = 4 * (B * (B-1) if dense else 2 * (B-1))

    def residual(theta):
        _, k = transition(theta, dense)
        r = []
        for d, _, _, p, _, q, _ in train:
            start = (p[0] + q[0]) / 2
            pred = predict(start, k, d, hmax=EARLY)
            r.append(cdf(trajectory(start, k[d, 0], PRE)[1:] - (p[1:3] + q[1:3])/2).ravel())
            r.append(cdf(pred[:, 1:] - np.array([p[3:], q[3:]])).ravel())
            if branch_weight:
                r.append(np.sqrt(branch_weight) * (branch(pred[:, 1:]) - cdf(q[3:] - p[3:])).ravel())
        r.append(.025 * (theta - anchor))
        return np.concatenate(r)

    result = least_squares(residual, np.full(n, anchor), bounds=(-6, 3), max_nfev=275)
    assert result.success, result.message
    return (*transition(result.x, dense), float(np.mean(result.fun**2)))


def empirical(pairs):
    # Each date, arm, stratum and well receives equal influence within a context.
    means = {}
    for key, a, count in pairs:
        d, day, actual, g, well = key
        means.setdefault((d, a, day, actual, g, well), []).append(count)
    k = np.zeros((2, 2, B, B))
    for d in (0, 1):
        for a in (0, 1):
            date_means = []
            for day in sorted({key[2] for key in means}):
                date_means.append(np.mean([np.mean(v, axis=0) for key, v in means.items()
                                           if key[:3] == (d, a, day)], axis=0))
            counts = np.mean(date_means, axis=0) + .0001
            k[d, a] = counts / counts.sum(axis=-1, keepdims=True)
    return k


def simplex(x):
    x = np.maximum(x, 0.)
    return x / x.sum(axis=-1, keepdims=True)


def direct_fit(series, hold, test, updated=False):
    out = []
    for d, _, g, p, _, q, _ in test:
        query = (p[PRE if updated else 0] + q[PRE if updated else 0]) / 2
        predictions = []
        for a in (0, 1):
            rows, targets = [], []
            for (dd, day, aa, gg, _), (vals, _) in series.items():
                if (dd, aa) == (d, a) and day != hold:
                    inputs = vals[PRE if updated else 0]
                    rows.append(np.r_[1., gg == 1, inputs])
                    targets.append(vals[PRE+1:PRE+EARLY+1])
            x, y = np.asarray(rows), np.asarray(targets)
            reg = np.diag([0., .02, .02, .02, .02, .02])
            pred = np.linalg.solve(x.T @ x + reg, x.T @ y.reshape(len(x), -1))
            predictions.append(simplex((np.r_[1., g == 1, query] @ pred).reshape(EARLY, B)))
        out.append(np.array(predictions))
    return out


def direct_extend(early, linear=False):
    tail = np.arange(1, 8)[:, None] * (early[:, 1:2] - early[:, :1]) if linear else 0.
    last = simplex(np.repeat(early[:, 1:2], 7, axis=1) + tail)
    return np.concatenate([early[:, :1], last], axis=1)


def swap_update(start, other_start, other_mid):
    # Transfer the multiplicative update of the other stratum within the same day/dose.
    eps = .006
    return simplex((start+eps) * (other_mid+eps) / (other_start+eps))


def errors(pred, p, q):
    actual = np.array([p[PRE+1:], q[PRE+1:]])
    return (np.mean(cdf(pred-actual)**2, axis=(0, 2)),
            np.mean((branch(pred)-branch(actual))**2, axis=1))


def main(args):
    inputs = [read_dose(args.panels / f"dose{d}.npz") for d in (1, 10)]
    file_hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                   for f in (args.panels / "dose1.npz", args.panels / "dose10.npz")}
    args.out.mkdir(parents=True, exist_ok=True)
    archive, report = {}, {}
    for hold in ("1", "2", "3"):
        series, eligible, pairs = panels(inputs, hold)
        train, test = groups(series, hold)
        assert len(train) == 8 and len(test) == 4
        models = {"snapshot": fit(train, False, 0.), "branch": fit(train, False, 1.),
                  "dense": fit(train, True, 1.)}
        model_path = {name: q for name, (q, _, _) in models.items()}
        k_emp = empirical(pairs)
        direct = direct_fit(series, hold, test)
        direct_updated = direct_fit(series, hold, test, updated=True)
        scores = {}
        detail = []
        for i, (d, day, g, p, p_full, q, q_full) in enumerate(test):
            start = (p[0] + q[0])/2
            observed_mid = (p[PRE] + q[PRE])/2
            j = next(r for r in test if r[0] == d and r[2] != g)
            other = (j[3][0] + j[5][0])/2
            preds = {}
            for name, (gen, k, _) in models.items():
                for dd in (0, 1):
                    for a in (0, 1):
                        np.testing.assert_allclose(np.linalg.matrix_power(k[dd, a], 8),
                                                   expm(4*gen[dd, a]), atol=1e-11, rtol=0)
                preds[name] = predict(start, k, d)[:, 1:]
                if name == "branch":
                    preds["skip"] = predict(start, k, d, mid=start)[:, 1:]
                    preds["swap"] = predict(start, k, d, mid=swap_update(
                        start, other, other @ k[d, 0] @ k[d, 0]))[:, 1:]
                    preds["updated"] = predict(start, k, d, mid=observed_mid)[:, 1:]
            preds["empirical"] = predict(start, k_emp, d)[:, 1:]
            preds["direct_capped"] = direct_extend(direct[i])
            preds["direct_linear"] = direct_extend(direct[i], linear=True)
            preds["direct_updated_capped"] = direct_extend(direct_updated[i])
            preds["direct_updated_linear"] = direct_extend(direct_updated[i], linear=True)
            preds["persistence"] = np.broadcast_to(start, (2, 8, B))
            for name, pred in preds.items():
                assert np.isfinite(pred).all() and (pred >= -1e-12).all()
                np.testing.assert_allclose(pred.sum(-1), 1., atol=1e-11, rtol=0)
                vals = [*errors(pred, p, q), *errors(pred, p_full, q_full)]
                scores.setdefault(name, []).append(vals)
            detail.append(dict(dose=d, stratum=g, arm_average_cut_rmse=float(np.sqrt(np.mean(cdf(
                observed_mid - start @ models["branch"][1][d, 0] @ models["branch"][1][d, 0])**2)))))
            archive[f"{hold}_{d}_{g}_observed"] = np.array([p, q, p_full, q_full])
            archive.update({f"{hold}_{d}_{g}_{k}": v for k, v in preds.items()})
        report[hold] = dict(coverage=eligible, detail=detail,
                            fit_error={name: v[2] for name, v in models.items()},
                            scores_by_half_hour={n: np.sqrt(np.mean(v, axis=0)).tolist()
                                                 for n, v in scores.items()})
        np.savez_compressed(args.out / f"operators_{hold}.npz", empirical=k_emp, **model_path)
    np.savez_compressed(args.out / "distributions.npz", **archive)
    (args.out / "summary.json").write_text(json.dumps(dict(
        hashes=file_hashes, metric_order=["factual", "branch", "complete_factual", "complete_branch"],
        held=report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
