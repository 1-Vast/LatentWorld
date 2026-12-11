"""Test cached probabilistic states on held WM989 clones and pairs of routes."""
import hashlib
from itertools import combinations
import json

import numpy as np
from scipy.special import ndtri

from wm989_switch_counts import ACTIONS, HERE, LABELS, ROUTES, read_counts


PAIRS = [(prefix, a, b) for prefix in ACTIONS
         for a, b in combinations([b for a, b in ROUTES if a == prefix], 2)]
NORMAL_QUANTILES = ndtri((np.arange(25) + .5) / 25)


def fit_flow(x, y):
    """One sampled interval of a scalar affine continuous-time Gaussian flow."""
    xm, ym = x.mean(), y.mean()
    slope = float(np.clip(np.mean((x - xm) * (y - ym)) / (x.var() + 1e-6), .01, 1.5))
    bias = float(ym - slope * xm)
    variance = float(np.mean((y - bias - slope * x) ** 2))
    return bias, slope, variance


def propagate(params, state, stochastic):
    bias, slope, variance = params
    mean, incoming_variance = state
    return np.stack([bias + slope * mean, slope ** 2 * incoming_variance + stochastic * variance])


def save_state(state):
    return np.frombuffer(state.tobytes(), dtype=state.dtype).reshape(state.shape)


def point(x):
    return np.stack([x, np.zeros_like(x)])


def features(x, prefix, suffix):
    a, b = np.eye(len(ACTIONS))[[ACTIONS.index(prefix), ACTIONS.index(suffix)]]
    expanded = np.c_[np.ones(len(x)), x, x ** 2 / 5]
    return np.column_stack([expanded, *(expanded * v for v in np.r_[a[:-1], b[:-1]])])


def fit_direct(x, y):
    penalty = np.eye(x.shape[1]) * (.001 * len(x))
    penalty[0, 0] = 0
    coef = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    return coef, (y - x @ coef) ** 2


def condition_center(x):
    return x - x.mean()


def mid_and_ends(z, key, train, test, pair, rng):
    prefix, left, right = pair
    late = [(a, b) for a, b in ROUTES if (a, b) not in {(prefix, left), (prefix, right)}]
    early_params = fit_flow(z[0, train], z[key[prefix], train])
    prefix_actual = z[key[prefix + "_update"], test]
    initial = z[0, test]
    checkpoint = save_state(propagate(early_params, point(initial), True))
    deterministic = save_state(propagate(early_params, point(initial), False))
    shuffled = checkpoint.copy()
    # Preserve initial state and initial-count strata while removing individual increments.
    strata = np.floor(initial / .5)
    residual = checkpoint[0] - initial
    for value in np.unique(strata):
        group = np.flatnonzero(strata == value)
        shuffled[0, group] = initial[group] + residual[rng.permutation(group)]

    def examples(routes, input_kind):
        early = [z[0 if input_kind == "initial" else key[a], train] for a, _ in routes]
        future = [z[key[a + "to" + b], train] for a, b in routes]
        return early, future

    cut_train, y = examples(late, "cut")
    start_train, _ = examples(late, "initial")
    y_concat = np.concatenate(y)
    pooled = fit_flow(np.concatenate(cut_train), y_concat)
    direct_x = np.concatenate([features(x, a, b) for x, (a, b) in zip(start_train, late)])
    updated_x = np.concatenate([features(x, a, b) for x, (a, b) in zip(cut_train, late)])
    joint_x = np.column_stack([updated_x, direct_x[:, [1, 2]], np.concatenate(cut_train) * np.concatenate(start_train)])
    direct_coef, direct_resid = fit_direct(direct_x, y_concat)
    update_coef, update_resid = fit_direct(updated_x, y_concat)
    joint_coef, joint_resid = fit_direct(joint_x, y_concat)
    change_y = y_concat - np.concatenate(cut_train)
    change_coef, _ = fit_direct(direct_x, change_y)
    update_change_coef, _ = fit_direct(updated_x, change_y)
    joint_change_coef, _ = fit_direct(joint_x, change_y)
    actual_state = save_state(point(prefix_actual))

    def branch(suffix):
        ids = [i for i, (_, b) in enumerate(late) if b == suffix]
        assert ids
        params = fit_flow(np.concatenate([cut_train[i] for i in ids]), np.concatenate([y[i] for i in ids]))
        dir_variance = np.mean(direct_resid.reshape(len(late), -1)[ids])
        upd_variance = np.mean(update_resid.reshape(len(late), -1)[ids])
        joint_variance = np.mean(joint_resid.reshape(len(late), -1)[ids])
        start_feats = features(initial, prefix, suffix)
        mid_feats = features(prefix_actual, prefix, suffix)
        test_joint = np.column_stack([mid_feats, start_feats[:, [1, 2]], initial * prefix_actual])
        direct = np.stack([start_feats @ direct_coef, np.full(len(initial), dir_variance)])
        updated = np.stack([mid_feats @ update_coef, np.full(len(initial), upd_variance)])
        updated_joint = np.stack([test_joint @ joint_coef, np.full(len(initial), joint_variance)])
        return {
            "open_stochastic": (checkpoint, propagate(params, checkpoint, True)),
            "open_deterministic": (deterministic, propagate(params, deterministic, False)),
            "open_pooled_suffix": (checkpoint, propagate(pooled, checkpoint, True)),
            "open_skip_predicted_cut": (point(initial), propagate(params, point(initial), True)),
            "open_shuffled_cut": (shuffled, propagate(params, shuffled, True)),
            "open_direct": (checkpoint, direct, start_feats @ change_coef),
            "open_zero_endpoint": (checkpoint, point(np.zeros_like(initial))),
            "updated_stochastic": (actual_state, propagate(params, actual_state, True)),
            "updated_direct": (actual_state, updated, mid_feats @ update_change_coef),
            "updated_joint_direct": (actual_state, updated_joint, test_joint @ joint_change_coef),
            "updated_pooled_suffix": (actual_state, propagate(pooled, actual_state, True)),
        }
    return branch(left), branch(right)


def amount_normal(state):
    """Equal-weight quantiles for the censored-at-zero log-relative-abundance readout."""
    loc, variance = state
    return np.maximum(loc[None, :] + NORMAL_QUANTILES[:, None] * np.sqrt(variance)[None, :], 0)


def endpoint(state, actual):
    qs = amount_normal(state)
    n = len(qs)
    crps = np.mean(abs(qs - actual), axis=0) - ((2 * np.arange(n) + 1 - n)[:, None] * qs).sum(0) / n ** 2
    return qs.mean(0), crps.mean()


def score(arms, targets, mid, mask):
    out = {}
    for model in arms[0]:
        predictions, crpss, deltas, mid_errors = [], [], [], []
        for branch, target in zip(arms, targets):
            state, future, *direct_change = branch[model]
            future_mean, crps = endpoint(future[:, mask], target[mask])
            predicted_mid = amount_normal(state[:, mask]).mean(0)
            predictions.append(future_mean)
            crpss.append(crps)
            change = direct_change[0][mask] if direct_change else future_mean - predicted_mid
            deltas.append(change - (target[mask] - mid[mask]))
            if not direct_change:
                mid_errors.append(np.mean((predicted_mid - mid[mask]) ** 2))
        contrast = predictions[0] - predictions[1]
        truth = targets[0][mask] - targets[1][mask]
        measured = np.stack([t[mask] for t in targets])
        out[model] = {
            "endpoint_mse": float(np.mean((np.stack(predictions) - measured) ** 2)),
            "endpoint_crps": float(np.mean(crpss)),
            "change_mse": float(np.mean(np.asarray(deltas) ** 2)),
            "branch_mse": float(np.mean((contrast - truth) ** 2)),
            "centered_branch_mse": float(np.mean((condition_center(contrast) - condition_center(truth)) ** 2)),
        }
        if mid_errors:
            out[model]["midpoint_mse"] = float(np.mean(mid_errors))
    out["no_individual_branch"] = {
        "centered_branch_mse": float(np.mean(condition_center(targets[0][mask] - targets[1][mask]) ** 2))}
    return out


def report_aggregate(folds, panel):
    result = {}
    for name, metrics in folds[0]["metrics"][panel].items():
        result[name] = {}
        for metric in metrics:
            # The physical menu has one mother culture. Equal prefix weights are descriptive.
            prefixes = [np.mean([f["metrics"][panel][name][metric] for f in folds if f["prefix"] == a])
                        for a in ACTIONS]
            average = np.mean(prefixes)
            label = metric.replace("_mse", "_rmse")
            result[name][label] = float(np.sqrt(average) if metric.endswith("_mse") else average)
    return result


def main():
    ids, counts, receipt = read_counts()
    keep = counts[0] >= 2
    fold_id = np.array([hashlib.sha256(name.encode()).digest()[0] % 3 for name in ids[keep]])
    z = np.log1p(1e6 * (counts[:, keep] / counts.sum(1, keepdims=True)))
    baseline = counts[0, keep]
    row_names = LABELS + [a + "_update" for a in ACTIONS]
    key = {name: i for i, name in enumerate(row_names)}
    rng = np.random.default_rng(5482)
    results = []
    leak_checks = 0
    for fold in range(3):
        train, test = fold_id != fold, fold_id == fold
        for pair in PAIRS:
            prefix, a, b = pair
            random_state = rng.bit_generator.state
            predictions = mid_and_ends(z, key, train, test, pair, rng)
            for reference in ("open_stochastic", "open_deterministic", "updated_stochastic"):
                np.testing.assert_array_equal(predictions[0][reference][0], predictions[1][reference][0])
            if fold == 0:
                changed = z.copy()
                changed[key[prefix], test] += 25
                changed[key[prefix + "_update"], test] += 60
                for suffix in (a, b):
                    changed[key[prefix + "to" + suffix], :] += 70
                audit_rng = np.random.default_rng()
                audit_rng.bit_generator.state = random_state
                audit = mid_and_ends(changed, key, train, test, pair, audit_rng)
                for before, after in zip(predictions, audit):
                    for name in before:
                        if name.startswith("open"):
                            for old, new in zip(before[name], after[name]):
                                np.testing.assert_array_equal(old, new)
                            leak_checks += 1
            labels = [z[key[prefix + "to" + suffix], test] for suffix in (a,b)]
            mid = z[key[prefix], test]
            masks = {"baseline_ge_2": baseline[test] >= 2, "baseline_ge_20": baseline[test] >= 20}
            results.append({"fold": fold, "prefix": prefix, "suffixes": [a, b],
                            "held_counts": {k: int(v.sum()) for k, v in masks.items()},
                            "metrics": {k: score(predictions, labels, mid, v) for k,v in masks.items()}})
    means = {k: report_aggregate(results, k) for k in results[0]["metrics"]}
    data = {"source": receipt, "n_clones": int(keep.sum()), "independent_mother_cultures": 1,
            "open_future_mutation_checks": leak_checks, "paired_route_folds": results,
            "n_clones_baseline_ge_20": int(np.count_nonzero(baseline >= 20)),
            "zero_read_fraction": {
                label: float(np.mean(counts[idx, keep] == 0)) for idx, label in enumerate(row_names)},
            "equal_prefix_aggregate": means}
    (HERE / "wm989_switch_scores.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"clones": int(keep.sum()), "checks": leak_checks, "scores": means}, indent=2), flush=True)


if __name__ == "__main__":
    main()
