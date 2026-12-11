"""Leave a whole culture out and predict induction now versus one week later."""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from rewind_branch_reliability import HERE


QUADRATURE, WEIGHTS = np.polynomial.hermite.hermgauss(12)
WEIGHTS /= np.sqrt(np.pi)
TASKS = (1, 2)


def dataset(libraries, minimum):
    by_replicate = {}
    for rep in (1, 2):
        names = sorted({name for week in TASKS for name, value in libraries[rep, week, "fibroblast"].items()
                        if value >= minimum})
        raw = {key: np.array([value[name] for name in names])
               for key, value in libraries.items() if key[0] == rep}
        # Normalize by all called, non-spike families before any initial-cohort selection.
        fibro = np.array([np.log1p(1e6 * raw[rep, week, "fibroblast"] /
                                  sum(libraries[rep, week, "fibroblast"].values()))
                          for week in range(1, 5)])
        end_raw = np.array([[raw[rep, week, side] for side in ("A", "B")] for week in range(1, 5)])
        by_replicate[rep] = (fibro, end_raw, np.array([raw[rep, week, "fibroblast"] >= minimum for week in TASKS]))
    return by_replicate


def fit_flow(fibro, eligible):
    source, outcome = [], []
    for week, keep in zip(TASKS, eligible):
        for step in range(week - 1, week + 1):
            source.append(fibro[step, keep])
            outcome.append(fibro[step+1, keep])
    x = np.concatenate(source)
    y = np.concatenate(outcome)
    slope = float(np.clip(np.mean((x - x.mean()) * (y - y.mean())) / (x.var() + 1e-5), .05, 1.4))
    bias = float(y.mean() - slope * x.mean())
    return bias, slope, float(np.mean((y - (bias + slope * x)) ** 2))


def advance(state, flow, variance):
    bias, slope, noise = flow
    m, v = state
    return np.array([bias + slope * m, slope**2 * v + variance * noise])


def logistic(features, y):
    mu = features.mean(0)
    scale = np.maximum(features.std(0), .1)
    x = np.c_[np.ones(len(features)), (features - mu) / scale]
    penalties = np.r_[0., np.full(features.shape[1], .005)]

    def loss(beta):
        z = x @ beta
        return (np.mean(np.logaddexp(0, z) - z * y) + .5 * (penalties @ beta**2),
                x.T @ (expit(z) - y) / len(y) + penalties * beta)

    prior = np.clip(y.mean(), 1e-5, 1 - 1e-5)
    solution = minimize(loss, np.r_[np.log(prior / (1 - prior)), np.zeros(features.shape[1])],
                        jac=True, method="BFGS", options={"gtol": 1e-8})
    if np.max(np.abs(solution.jac)) > 1e-6:
        raise RuntimeError(solution.message)

    def predict(z):
        return expit(solution.x[0] + (z - mu) / scale @ solution.x[1:])
    return predict


def readout(z, clock):
    x = np.maximum(z, 0.)
    return np.column_stack((x, np.sqrt(x), np.broadcast_to(clock, x.shape)))


def read_state(state, head, clock):
    mu, variance = state
    points = (mu[None] + np.sqrt(2 * variance)[None] * QUADRATURE[:, None]).ravel()
    out = head(readout(points, clock))
    return WEIGHTS @ out.reshape(len(QUADRATURE), len(mu))


def direct_features(initial, week, delay):
    return np.column_stack([readout(initial, week), np.full(len(initial), delay), initial * delay])


def fit_heads(train, detect):
    fibro, detected, masks = train
    x, y, direct_x, updated_x = [], [], [], []
    for week, keep in zip(TASKS, masks):
        for delay in (0, 1):
            t = week + delay
            observation = (detected[t][:, keep] >= detect).mean(0)
            y.append(observation)
            x.append(readout(fibro[t, keep], t))
            direct_x.append(direct_features(fibro[week-1, keep], week, delay))
            updated_x.append(direct_features(fibro[week, keep], week, delay))
    labels = np.concatenate(y)
    return tuple(logistic(np.concatenate(f), labels) for f in (x, direct_x, updated_x))


def scores_pair(probability, target):
    delta = probability[1] - probability[0]
    real = target[1] - target[0]
    residual = delta - real
    return {"brier": float(np.mean((probability - target) ** 2)),
            "branch_mse": float(np.mean(residual**2)),
            "centered_branch_mse": float(np.var(residual)),
            "endpoint_by_arm": (probability - target).mean(1).tolist()}


def linear_change(z, target, query):
    # Match the base encoder. A fixed penalty stabilizes small replicate support.
    center, scale = z.mean(), max(float(z.std()), .1)
    x = (z - center) / scale
    b = np.mean(x * (target - target.mean())) / (np.mean(x**2) + .1)
    return target.mean() + b * ((query - center) / scale)


def evaluate(data, detect):
    by_replicate = {}
    for rep, (fibro, endpoints, masks) in data.items():
        (x, y, train_mask), = [v for k, v in data.items() if k != rep]
        flow = fit_flow(x, train_mask)
        head, direct, direct_observed = fit_heads((x, y, train_mask), detect)
        results = {}
        for week, keep in zip(TASKS, masks):
            prior = fibro[week-1, keep]
            actual = fibro[week, keep]
            target = np.stack([(endpoints[t][:, keep] >= detect).mean(0) for t in (week, week+1)])
            scores = {}
            for noise in (False, True):
                initial = np.stack((prior, np.zeros_like(prior)))
                updated = np.stack((actual, np.zeros_like(actual)))
                name = "random" if noise else "deterministic"
                predicted = advance(initial, flow, noise)
                cached = np.frombuffer(predicted.tobytes(), dtype=predicted.dtype).reshape(predicted.shape)
                separate = advance(cached, flow, noise)
                np.testing.assert_array_equal(separate, advance(predicted, flow, noise))
                for condition, start in (("open", cached), ("observed_cut", updated)):
                    arm1 = read_state(start, head, week)
                    arm2 = read_state(advance(start, flow, noise), head, week + 1)
                    scores[f"{condition}_{name}"] = scores_pair(np.stack((arm1, arm2)), target)
                change = separate[0] - cached[0] - (fibro[week+1, keep] - actual)
                scores[f"open_{name}"]["change_mse"] = float(np.mean(change**2))
                after_update = advance(updated, flow, noise)[0] - actual
                scores[f"observed_cut_{name}"]["change_mse"] = float(
                    np.mean((after_update - (fibro[week+1, keep] - actual))**2))
            same_info = np.stack([direct(direct_features(prior, week, delay)) for delay in (0, 1)])
            scores["open_direct"] = scores_pair(same_info, target)
            cut_info = np.stack([direct_observed(direct_features(actual, week, delay)) for delay in (0, 1)])
            scores["observed_cut_direct"] = scores_pair(cut_info, target)
            true_change = fibro[week+1, keep] - actual
            fit_keep = train_mask[week-1]
            train_change = x[week+1, fit_keep] - x[week, fit_keep]
            scores["open_direct"]["change_mse"] = float(np.mean(
                (linear_change(x[week-1, fit_keep], train_change, prior) - true_change)**2))
            scores["observed_cut_direct"]["change_mse"] = float(np.mean(
                (linear_change(x[week, fit_keep], train_change, actual) - true_change)**2))
            # Use training controls for the unconditional dose/clock response.
            ref = [float((y[week + delay][:, train_mask[week - 1]] >= detect).mean()) for delay in (0, 1)]
            scores["clock_only"] = scores_pair(np.broadcast_to(np.array(ref)[:, None], target.shape), target)
            scores["zero_branch"] = {"branch_mse": float(np.mean((target[1] - target[0])**2)),
                                     "centered_branch_mse": float(np.var(target[1] - target[0]))}
            results[f"week_{week+1}_versus_{week+2}"] = {
                "count": int(sum(keep)), "detected_sister_fraction": target.mean(1).tolist(), "scores": scores,
            }
        by_replicate[rep] = {"subtasks": results, "transition": list(flow)}
    base = next(iter(by_replicate[1]["subtasks"].values()))["scores"]
    summary = {}
    for method, metrics in base.items():
        summary[method] = {}
        for metric in metrics:
            if metric == "endpoint_by_arm":
                continue
            values = np.mean([item["scores"][method][metric] for d in by_replicate.values()
                              for item in d["subtasks"].values()])
            label = metric.replace("_mse", "_rmse")
            summary[method][label] = float(np.sqrt(values) if metric.endswith("_mse") else values)
    return {"replicates": by_replicate, "equal_culture_summary": summary}


def report(data, source):
    panels = {}
    for depth, libraries in data.items():
        panels[depth] = {}
        for count, detect in ((3, 2), (5, 2), (5, 3)):
            panel = evaluate(dataset(libraries, count), detect)
            panels[depth][f"initial_{count}_detected_{detect}"] = panel
    out = {"source": source, "tasks": "induce at the predicted cut or after one extra culture week",
           "panels": panels}
    (HERE / "rewind_timecourse_scores.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf8")
    print(json.dumps(panels["full"]["initial_5_detected_2"]["equal_culture_summary"], indent=2))
