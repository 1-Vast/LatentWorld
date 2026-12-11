"""Separate the A204 response feature, physical clock, and measured update."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from a204 import load_panel


TAUS = (2., 4., 7., 14., 28.)
SIGN = np.array([1., -1., -1., 1.])


def kernel(time, name, tau):
    if name == "exponential":
        return -tau * np.expm1(-time / tau) / 14
    if name == "rational":
        return time / (1 + time / tau) / 14
    if name == "capped":
        return np.minimum(time, 7) / 14
    return time / 14


def inputs(paths, q, time, mode, tau):
    memory = np.array([q[h] - q[a] for h, a in paths])
    suffix = np.array([q[a] for _, a in paths])
    timed_memory = memory[:, None] * kernel(time, mode, tau)[None, :]
    action_features = np.column_stack((np.ones(len(paths)), suffix))
    return timed_memory[:, :, None] * action_features[:, None, :]


def regression(x, y):
    x = x.reshape(-1, 2)
    scale = len(x)
    return np.linalg.solve(x.T @ x / scale + .01 * np.eye(2), x.T @ y.ravel() / scale)


def fit(paths, q, times, residual, mode):
    groups = [tuple(sorted(pair)) for pair in paths]
    splits = [np.array([pair == key for pair in groups]) for key in sorted(set(groups))]
    options = TAUS if mode in ("exponential", "rational") else (1.,)
    cv = []
    for tau in options:
        x = inputs(paths, q, times, mode, tau)
        held = np.empty_like(residual)
        group_errors = []
        for partition in splits:
            held[partition] = x[partition] @ regression(x[~partition], residual[~partition])
            group_errors.append(np.mean((held[partition] - residual[partition]) ** 2))
        cv.append((float(np.mean(group_errors)), tau, held))
    loss, tau, held = min(cv, key=lambda item: item[0])
    beta = regression(inputs(paths, q, times, mode, tau), residual)
    early_increment_error = (held[:, 1] - held[:, 0]) - (residual[:, 1] - residual[:, 0])
    return tau, beta, float(np.mean(early_increment_error ** 2)), loss


def score(truth, pred, select):
    delta = pred - truth
    result = {
        "arm_mse": np.mean(delta ** 2, axis=0).tolist(),
        "branch_mse": np.mean((delta[::2] - delta[1::2]) ** 2, axis=0).tolist(),
        "double": (SIGN @ pred).tolist(),
        "double_mse": ((SIGN @ delta) ** 2).tolist(),
    }
    if select:
        y, yhat = [x.reshape(2, 2, -1) for x in (truth, pred)]
        minimal = np.isclose(yhat, yhat.min(axis=1, keepdims=True), rtol=0., atol=1e-12)
        result["regret"] = np.mean((minimal * y).sum(axis=1) / minimal.sum(axis=1)
                                   - y.min(axis=1), axis=0).tolist()
    return result


def run(out, hold_reciprocal):
    days, counts = load_panel()
    drug = sorted({h for h, _ in counts})
    expr = {key: np.log(np.asarray(value, dtype=float)) for key, value in counts.items()}
    dt = days[5:] - days[4]
    np.testing.assert_array_equal(dt, [4, 7, 11, 14])
    assert len(drug) == 4 and len(expr) == 16
    pre = np.array([expr[a, a][4] - expr[a, a][0] for a in drug])
    q = dict(zip(drug, (pre - pre.mean()) / pre.std()))
    reference = {a: expr[a, a][5:] - expr[a, a][4] for a in drug}
    for (h, a), values in expr.items():
        np.testing.assert_allclose(values[4], expr[h, h][4], rtol=0., atol=1e-12)
        assert np.all(np.isfinite(values[4:]))
    open_rows, update_rows, archived = [], [], []
    replay_error = 0.
    for first in combinations(drug, 2):
        second = [a for a in drug if a not in first]
        held = list(product(first, second))
        swapped = list(product(first[::-1], second))
        excluded = set(held)
        if hold_reciprocal:
            excluded.update(product(second, first))
        paths = [(h, a) for h, a in product(drug, repeat=2) if h != a and (h, a) not in excluded]
        assert len(paths) == (4 if hold_reciprocal else 8)
        target = np.array([expr[h, a][5:] - expr[h, a][4] for h, a in held])
        design_residual = [expr[h, a][5:] - expr[h, a][4] - reference[a] for h, a in paths]
        response = np.stack(design_residual)[:, :2]
        age = np.array([reference[a] for _, a in held])
        symmetric = []
        for h, a in held:
            old = np.interp(dt, np.r_[0, days], np.r_[0, expr[h, h]])
            new = np.interp(dt, np.r_[0, days], np.r_[0, expr[a, a]])
            symmetric.append((reference[a] + expr[h, h][5:] - old + new - expr[h, h][4]) / 2)
        age_blind = age.copy()
        age_blind[:, 2:] = age[:, 1:2] + (age[:, 1:2] - age[:, :1]) * (dt[2:] - 7) / 3
        observed_late = target[:, 2:] - target[:, 1:2]
        fold = "+".join(first) + "__" + "+".join(second)
        pack = {"fold": fold, "paths": held, "truth": target.tolist(), "fits": {}, "open": {}, "updated": {}}
        effects = {"reference": np.zeros_like(target)}
        for model in ("exponential", "rational", "linear", "capped"):
            tau, beta, noise, loss = fit(paths, q, dt[:2], response, model)
            effects[model] = inputs(held, q, dt, model, tau) @ beta
            pack["fits"][model] = {"tau": tau, "beta": beta.tolist(), "early_pair_cv_mse": loss}
            if model == "exponential":
                effect = effects[model]
                swap = inputs(swapped, q, dt, model, tau) @ beta
                np.testing.assert_allclose(SIGN @ (effect + swap), 0., rtol=0., atol=1e-12)
                effects["exponential_swap"] = swap
                d0 = np.array([q[h] - q[a] for h, a in held])
                memory7 = d0 * np.exp(-7. / tau)
                gain_a = beta[0] + beta[1] * np.array([q[a] for _, a in held])
                direct = (gain_a * d0)[:, None] * kernel(dt, "exponential", tau)
                resume = (gain_a * memory7)[:, None] * kernel(dt[2:] - 7, "exponential", tau)
                replay_error = max(replay_error, float(np.max(abs(direct - effect))),
                                   float(np.max(abs(effect[:, 1:2] + resume - effect[:, 2:]))))
                train_memory7 = np.array([q[h] - q[a] for h, a in paths]) * np.exp(-7. / tau)
                variance = np.var(train_memory7)
                c = gain_a * tau * np.expm1(3. / tau) / 14
                observed_residual_step = (target[:, 1] - target[:, 0]) - (age[:, 1] - age[:, 0])
                innovation = observed_residual_step - c * memory7
                posterior7 = memory7 + variance * c * innovation / (variance * c ** 2 + max(noise, 1e-12))
                updated = (gain_a * posterior7)[:, None] * kernel(dt[2:] - 7, "exponential", tau)
                pack["memory_time7"] = {"prior": memory7.tolist(), "updated": posterior7.tolist(),
                                        "increment_cv_mse": noise, "prior_variance": float(variance)}
        np.testing.assert_allclose(effects["linear"][:, :2], effects["capped"][:, :2], rtol=0., atol=1e-12)
        for budget, common in (("known_reference", age), ("blind_reference", age_blind)):
            pred = {k: common + v for k, v in effects.items()}
            if budget == "known_reference":
                pred["symmetric"] = np.asarray(symmetric)
            pack["open"][budget] = {k: v.tolist() for k, v in pred.items()}
            for name, v in pred.items():
                open_rows.append({"fold": fold, "budget": budget, "model": name,
                                  "origin": score(target[:, 2:], v[:, 2:], True),
                                  "after_day7": score(observed_late, v[:, 2:] - v[:, 1:2], False)})
            late_common = common[:, 2:] - common[:, 1:2]
            arm_updates = {"reference_carry": late_common,
                           "continue_recent_residual_slope":
                               late_common + observed_residual_step[:, None] * (dt[2:] - 7) / 3,
                           "readout_only": late_common + resume,
                           "readout_and_memory": late_common + updated}
            np.testing.assert_allclose(arm_updates["readout_only"],
                                       pred["exponential"][:, 2:] - pred["exponential"][:, 1:2],
                                       rtol=0., atol=1e-12)
            pack["updated"][budget] = {k: (target[:, 1:2] + v).tolist() for k, v in arm_updates.items()}
            for name, v in arm_updates.items():
                update_rows.append({"fold": fold, "budget": budget, "model": name,
                                    "after_day7": score(observed_late, v, False)})
        archived.append(pack)
    assert replay_error < 1e-12
    out.mkdir(exist_ok=True, parents=True)
    scores = {"times": dt[2:].tolist(), "replay_error": replay_error, "state_input": q,
              "hold_reciprocal": hold_reciprocal,
              "true_double": {r["fold"]: (SIGN @ np.asarray(r["truth"])).tolist() for r in archived},
              "open": open_rows, "updated": update_rows}
    for name, value in (("predictions", archived), ("scores", scores)):
        (out / (name + ".json")).write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hold-reciprocal", action="store_true")
    args = parser.parse_args()
    run(args.out, args.hold_reciprocal)
