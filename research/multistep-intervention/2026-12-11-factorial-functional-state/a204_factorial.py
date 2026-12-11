"""Hold observed A204 history-by-action blocks and late endpoints out of fitting."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from a204 import load_panel


SIGN = np.array([1., -1., -1., 1.])


def features(q, h, a, dt, mode, tau=7., prior=None):
    base = dt / 14.
    elapsed = -tau * np.expm1(-dt/tau) / 14 if mode == "flow" else base
    r = q[h] if prior is None else prior
    regular = (r-q[a]) * np.array([elapsed, q[a]*elapsed])
    return np.r_[regular, regular*base] if mode == "quadratic" else regular


def design(q, labels, delta, mode, tau, prior=None):
    return np.array([[features(q, h, a, t, mode, tau, prior) for t in delta] for h, a in labels])


def contrast_rows(labels, y, x):
    known = dict(zip(labels, range(len(labels))))
    axes = sorted({v for pair in labels for v in pair})
    zs, fs = [], []
    for left in combinations(axes, 2):
        for right in combinations(axes, 2):
            arms = list(product(left, right))
            if all(arm in known for arm in arms):
                rows = [known[arm] for arm in arms]
                fs.extend(np.einsum("a,atp->tp", SIGN, x[rows]))
                zs.extend(SIGN @ y[rows])
    return np.asarray(fs), np.asarray(zs)


def estimate(labels, res, matrix, branch_weight):
    x = matrix.reshape(-1, matrix.shape[-1])
    y = res.ravel()
    v, z = contrast_rows(labels, res, matrix)
    share = branch_weight if len(z) else 0.
    gram = (1-share) * (x.T @ x) / len(x)
    rhs = (1-share) * (x.T @ y) / len(x)
    if share:
        gram += share * (v.T @ v) / len(v)
        rhs += share * (v.T @ z) / len(v)
    return np.linalg.solve(gram + .01*np.eye(len(gram)), rhs)


def train(q, labels, early, residual, branch_weight, mode):
    ranges = (2., 4., 7., 14., 28.) if mode == "flow" else (0.,)
    groups = [tuple(sorted(row)) for row in labels]
    scores = {}
    for tau in ranges:
        table = design(q, labels, early, mode, tau)
        mse = []
        for group in sorted(set(groups)):
            keep = np.array([key != group for key in groups])
            states = [x for x, fit in zip(labels, keep) if fit]
            b = estimate(states, residual[keep], table[keep], branch_weight)
            mse.append(np.mean((table[~keep]@b-residual[~keep])**2))
        scores[tau] = float(np.sqrt(np.mean(mse)))
    selected = min(scores, key=scores.get)
    coeff = estimate(labels, residual, design(q, labels, early, mode, selected), branch_weight)
    return selected, scores, coeff


def verify_composition(q, tau):
    for start, equilibrium in product(q.values(), q.values()):
        target = equilibrium / -np.expm1(-14./tau)
        next_start, next_ref = [target + (s-target)*np.exp(-7/tau) for s in (start, equilibrium)]
        first = (start-equilibrium) * -tau*np.expm1(-7/tau)
        second = (next_start-next_ref) * -tau*np.expm1(-7/tau)
        whole = (start-equilibrium) * -tau*np.expm1(-14/tau)
        np.testing.assert_allclose(first+second, whole, atol=1e-12, rtol=0)


def run(out):
    days, counts = load_panel()
    out.mkdir(exist_ok=True, parents=True)
    drugs = sorted(set(h for h, _ in counts))
    log = {k: np.log(np.asarray(v, dtype=float)) for k, v in counts.items()}
    assert len(drugs) == 4 and len(counts) == 16 and days[4] == 14
    assert all(np.isfinite(y[4:]).all() for y in log.values())
    assert all(np.isfinite(log[a, a]).all() for a in drugs)
    support = [(h, a) for h in drugs for a in drugs if h != a]
    delta = days[5:] - days[4]
    pre_growth = np.array([log[a, a][4]-log[a, a][0] for a in drugs])
    q = dict(zip(drugs, (pre_growth-pre_growth.mean())/pre_growth.std()))

    def observed(h, a):
        np.testing.assert_allclose(log[h, a][4], log[h, h][4], atol=1e-12, rtol=0)
        return log[h, a][5:] - log[h, a][4]

    def age(a):
        return log[a, a][5:] - log[a, a][4]

    def symmetric(h, a):
        def curve(k, t):
            return np.interp(t, np.r_[0, days], np.r_[0, log[k, k]])
        return (age(a)+curve(h, days[5:])-curve(h, delta)+curve(a, delta)-log[h, h][4])/2

    diagnostics, scores, full = {}, {}, {}
    for left in combinations(drugs, 2):
        right = tuple(a for a in drugs if a not in left)
        held = list(product(left, right))
        remaining = [k for k in support if k not in held]
        residual = np.stack([observed(h, a)[:2]-age(a)[:2] for h, a in remaining])
        truth = np.stack([observed(h, a)[2:] for h, a in held])
        base = np.stack([age(a)[2:] for h, a in held])
        predicted = {"age":base, "symmetric":np.stack([symmetric(h, a)[2:] for h, a in held])}
        label = "+".join(left) + "__" + "+".join(right)
        diagnostics[label] = dict(early_paths=len(remaining), calibrated={}, held_paths=held)
        for mode, bw in product(("flow", "direct", "quadratic"), (0.,.5)):
            tau, cv, beta = train(q, remaining, delta[:2], residual, bw, mode)
            name = mode + ("_paired" if bw else "_facts")
            predicted[name] = base + design(q, held, delta[2:], mode, tau) @ beta
            diagnostics[label]["calibrated"][name] = dict(tau=tau, cv=cv, coeff=beta.tolist())
            if mode == "flow":
                verify_composition(q, tau)
                swap = base + design(q, list(product(left[::-1], right)), delta[2:], mode, tau) @ beta
                skip = base + design(q, held, delta[2:], mode, tau, prior=0.) @ beta
                np.testing.assert_allclose(SIGN @ skip, 0., atol=1e-12, rtol=0)
                np.testing.assert_allclose(SIGN @ (swap+predicted[name]), 0., atol=1e-12, rtol=0)
                predicted[name+"_swap"] = swap
                predicted[name+"_zero_memory"] = skip
        for name, val in predicted.items():
            actual_double = SIGN @ truth
            simulated = SIGN @ val
            sim_sign = np.sign(np.where(np.abs(simulated) < 1e-10, 0., simulated))
            error = val - truth
            es = error.reshape(2,2,-1)
            real, pred = truth.reshape(2,2,-1), val.reshape(2,2,-1)
            selected = np.isclose(pred, pred.min(axis=1, keepdims=True), atol=1e-12, rtol=0)
            regret = ((selected*real).sum(axis=1)/selected.sum(axis=1) - real.min(axis=1)).mean(axis=0)
            scores.setdefault(name, []).append(dict(fold=label, truth=actual_double.tolist(), pred=simulated.tolist(),
                factual_mse=(error**2).mean(0).tolist(), branch_mse=((es[:, 1]-es[:, 0])**2).mean(0).tolist(),
                double_mse=((simulated-actual_double)**2).tolist(), regret=regret.tolist(),
                direction=np.equal(np.sign(actual_double), sim_sign).astype(int).tolist()))
        full[label] = dict(held=held, truth=truth.tolist(), forecasts={k:v.tolist() for k,v in predicted.items()})
    summary = {n:{k:np.mean([r[k] for r in rows],axis=0).tolist()
                  for k in ("factual_mse","branch_mse","double_mse","regret","direction")}
               for n, rows in scores.items()}
    report = dict(days=delta[2:].tolist(), settings=diagnostics, scores=summary, folds=scores)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    (out/"predictions.json").write_text(json.dumps(full, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
