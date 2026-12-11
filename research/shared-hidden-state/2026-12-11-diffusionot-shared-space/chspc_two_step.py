"""Evaluate composition rollouts across two measured intervals in held experiments."""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from chspc_flow import FATE, arrays, direct, features, multigroup, read


HERE = Path(__file__).resolve().parent


def wells(observations):
    for unit, block in observations.groupby("unit", sort=True):
        exp = int(block.exp_id.iloc[0])
        if exp not in {3, 4, 5, 6, 7, 8}:
            continue
        days = {}
        for day, cells in block.groupby("day", sort=True):
            labels = np.array([FATE.index(label) for label in cells.type])
            if len(labels) >= 2:
                days[float(day)] = labels
        if len(days) >= 2:
            yield exp, unit, str(block.condition.iloc[0]), days


def probability(labels):
    return np.bincount(labels, minlength=len(FATE)) / len(labels)


def joint_features(a, start, cut, stop, initial, observed, count):
    base = features(a, cut, stop - cut, observed, count)
    condition = np.eye(count)[a]
    history = np.c_[start / 10, (cut - start) / 5, initial]
    return np.c_[base, history, (condition[:, :, None] * history[:, None]).reshape(len(a), -1)]


def evaluate_fold(data, held, rng):
    training = [row for row in data if row[0] != held]
    testing = [row for row in data if row[0] == held and len(row[3]) == 3]
    conditions = sorted({r[2] for r in training} & {r[2] for r in testing})
    training = [row for row in training if row[2] in conditions]
    testing = [row for row in testing if row[2] in conditions]
    if not testing:
        return None
    adjacent, all_pairs, joint_x, joint_y = [], [], [], []
    split_train = np.random.default_rng(5100 + held)
    for exp, unit, medium, days in training:
        times = list(days)
        if len(times) == 3 and len(days[times[1]]) >= 4:
            start, cut, stop = times
            earlier = probability(days[start])
            labels = days[cut]
            observed = probability(split_train.permutation(labels)[:len(labels) // 2])
            joint_x.append(joint_features(np.array([conditions.index(medium)]),
                                          np.array([start]), np.array([cut]), np.array([stop]),
                                          earlier[None], observed[None], len(conditions))[0])
            joint_y.append(probability(days[stop]))
        for i, start in enumerate(times):
            for j in range(i + 1, len(times)):
                stop = times[j]
                row = (exp, unit, medium, start, stop - start,
                       probability(days[start]), probability(days[stop]))
                all_pairs.append(row)
                if j == i + 1:
                    adjacent.append(row)
    tr = arrays(adjacent, conditions)
    ridge = arrays(all_pairs, conditions)
    ridge_x = features(*ridge[2:6], len(conditions))
    q = multigroup(tr, conditions, "conditional")
    pooled = multigroup(tr, conditions, "pooled")
    fits = {"shared_flow": q, "action_free_flow": pooled}
    scores = {"open": {}, "open_on_update_subset": {}, "observed_update": {}}
    support = {}
    for _, _, medium, days in testing:
        start, cut, stop = days
        labels = days[cut]
        group = support.setdefault(medium, dict(open=0, observed_update=0))
        group["open"] += 1
        a = conditions.index(medium)
        initial, cut_truth, terminal = map(probability, (days[start], labels, days[stop]))

        def ridge_prediction(t, end, vector):
            x = features(np.array([a]), np.array([t]), np.array([end - t]),
                         vector[None], len(conditions))
            return direct(ridge_x, ridge[-1], x)[0]

        def open_predictions():
            predictions = {
                "direct": (ridge_prediction(start, cut, initial),
                           ridge_prediction(start, stop, initial)),
                "persistence": (initial, initial),
            }
            for name, generators in fits.items():
                first = expm(generators[a] * (cut - start) / 5)
                second = expm(generators[a] * (stop - cut) / 5)
                cached = initial @ first
                saved = np.frombuffer(cached.tobytes(), dtype=cached.dtype)
                future = saved @ second
                np.testing.assert_allclose(future, initial @ expm(generators[a] * (stop - start) / 5),
                                           atol=1e-11, rtol=0)
                predictions[name] = (cached, future)
            return predictions

        def record(panel, predictions, measured_cut):
            for name, (x, y) in predictions.items():
                err = np.array([x - measured_cut, y - terminal,
                                (y - x) - (terminal - measured_cut)])
                scores[panel].setdefault(name, []).append(np.mean(err ** 2, axis=1))

        open_loop = open_predictions()
        record("open", open_loop, cut_truth)
        if len(labels) >= 4:
            group["observed_update"] += 1
            split = rng.permutation(labels)
            update = probability(split[:len(split) // 2])
            evaluate_cut = probability(split[len(split) // 2:])
            updated = {"direct": (update, ridge_prediction(cut, stop, update)),
                       "persistence": (update, update)}
            if joint_x:
                feature = joint_features(np.array([a]), np.array([start]), np.array([cut]),
                                         np.array([stop]), initial[None], update[None], len(conditions))
                updated["direct_joint"] = (update, direct(np.stack(joint_x), np.stack(joint_y), feature)[0])
            for name, generators in fits.items():
                later = expm(generators[a] * (stop - cut) / 5)
                updated[name] = (update, update @ later)
            record("open_on_update_subset", open_loop, evaluate_cut)
            record("observed_update", updated, evaluate_cut)

    return {"experiment": held, "support": support, "training_wells": len(training),
            "training_adjacent": len(adjacent), "training_all_pairs": len(all_pairs),
            "training_joint": len(joint_x),
            "unsupported_wells": sum(row[0] == held and len(row[3]) == 3 for row in data) - len(testing),
            "mse": {panel: {model: np.mean(rows, axis=0).tolist() for model, rows in models.items()}
                    for panel, models in scores.items()}}


def main():
    observations, source = read()
    data = list(wells(observations))
    rng = np.random.default_rng(74912)
    folds = [fold for held in (4, 5, 6) if (fold := evaluate_fold(data, held, rng)) is not None]
    def pooled(panel):
        groups = [f["mse"][panel] for f in folds if f["mse"][panel]]
        common_models = set.intersection(*(set(group) for group in groups)) if groups else set()
        return {model: np.sqrt(np.mean([g[model] for g in groups], axis=0)).tolist()
                for model in sorted(common_models)}

    panels = ("open", "open_on_update_subset", "observed_update")
    output = {"source": source, "metrics": ["midpoint", "endpoint", "post_cut_change"],
              "units": "clone-culture well nested within experiment",
              "rmse_equal_experiment": {panel: pooled(panel) for panel in panels}, "folds": folds,
              "scope": "Same assigned culture medium through both intervals. No paired switch."}
    (HERE / "chspc_two_step_scores.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({**output["rmse_equal_experiment"],
                      "support": {f["experiment"]: f["support"] for f in folds}}, indent=2))


if __name__ == "__main__":
    main()
