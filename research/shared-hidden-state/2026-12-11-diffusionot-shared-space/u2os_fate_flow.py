"""Position-held microscopy benchmark of cached pre-dose fate compositions."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares


HERE = Path(__file__).resolve().parent
STATES = ("live", "divided", "apoptotic", "unobserved")
AREA_CUT = 2500
DOSES = ("Control", "Low", "Medium", "High")
TIMES = (72, 96, 144, 192)


def datasets(annotated):
    assert annotated["area_cut_px"] == AREA_CUT
    result = {}
    for name, v in annotated["films"].items():
        if v["dose"] in DOSES:
            values = []
            for t in TIMES:
                bag = v["landmarks"][str(t)]
                values.append([bag["small_live"], bag["live"] - bag["small_live"],
                               *(bag[s] for s in STATES[1:])])
            values = np.array(values, dtype=float)
            np.testing.assert_allclose(values.sum(1), v["initial_cells"], atol=1e-9, rtol=0)
            result.setdefault(v["dose"], []).append((name, values / v["initial_cells"]))
    return {dose: sorted(records) for dose, records in result.items()}


def fit(rows):
    source, target, duration, weight = zip(*rows)
    source, target, duration, weight = map(np.asarray, (source, target, duration, weight))
    unique, index = np.unique(duration, return_inverse=True)

    origin = np.repeat([0, 1, 4], 4)
    destination = np.concatenate([np.delete(np.arange(5), i) for i in [0, 1, 4]])

    def generator(values):
        q = np.zeros((5, 5))
        rates = np.exp(values)
        q[origin, destination] = rates
        return q - np.diag(q.sum(axis=1))

    def objective(values):
        q = generator(values)
        kernel = np.array([expm(q * d) for d in unique])
        prediction = np.einsum("ij,ijk->ik", source, kernel[index])
        return np.r_[((prediction - target) * np.sqrt(weight[:, None])).ravel(), .005 * (values + 3)]

    opt = least_squares(objective, np.full(len(origin), -3.), bounds=(-9., 1.5), max_nfev=250)
    if not opt.success:
        raise RuntimeError(opt.message)
    return generator(opt.x)


def regress(x, y):
    # Paired time values are kept together and the outcome is composition-preserving.
    dx = x - x.mean(0)
    dy = y - y.mean(0)
    coef = np.linalg.solve(dx.T @ dx + .1 * np.eye(x.shape[1]), dx.T @ dy)
    return x.mean(0), y.mean(0), coef


def forecast(baseline, x, positive=True):
    xm, ym, coef = baseline
    estimates = ym + (x - xm) @ coef
    if not positive:
        return estimates
    estimates = np.maximum(estimates, 0.)
    return estimates / estimates.sum(1, keepdims=True)


def observed_fates(x):
    return np.concatenate((x[..., :2].sum(axis=-1, keepdims=True), x[..., 2:]), axis=-1)


def run(data):
    nfolds = 3
    folds = []
    parts = {d: np.array_split(np.arange(len(rows)), nfolds) for d, rows in data.items()}
    for k in range(nfolds):
        train = {dose: np.array([s for j, (_, s) in enumerate(rows) if j not in parts[dose][k]])
                 for dose, rows in data.items()}
        test = {dose: np.array([rows[j][1] for j in parts[dose][k]]) for dose, rows in data.items()}
        common_first = [(x[0], x[1], 1., 1 / len(s) / len(train)) for s in train.values() for x in s]
        downstream = {
            dose: [(x[i], x[i+1], 2., 1 / len(s) / 2) for x in s for i in (1, 2)]
            for dose, s in train.items()
        }
        q_first = fit(common_first)
        q_arms = {dose: fit(rows) for dose, rows in downstream.items()}
        n_doses = len(downstream)
        pooled = fit([(x, y, t, w / n_doses) for rows in downstream.values() for x, y, t, w in rows])
        dose_scores = {}
        profiles = {}
        for dose, measured in test.items():
            source = measured[:, 0]
            middle = measured[:, 1]
            start_cache = source @ expm(q_first)
            reloaded = np.frombuffer(start_cache.tobytes(), dtype=start_cache.dtype).reshape(start_cache.shape)
            for q in q_arms.values():
                np.testing.assert_allclose(reloaded @ expm(2*q) @ expm(2*q), start_cache @ expm(4*q), atol=1e-11)
            joint = train[dose]
            # State-only initial frequency is the same basis for both flow and direct.
            pred_q = expm(4*q_arms[dose])
            endpoints = {
                "open": reloaded @ pred_q,
                "open_no_action": reloaded @ expm(4*pooled),
                "open_direct": forecast(regress(joint[:, 0], joint[:, -1]), source),
                "open_dose_mean": np.tile(joint[:, -1].mean(0), (len(source), 1)),
                "updated": middle @ pred_q,
                "updated_direct": forecast(regress(joint[:, 1], joint[:, -1]), middle),
                "updated_no_action": middle @ expm(4*pooled),
            }
            change_target = measured[:, -1] - middle
            changes = {
                "open": endpoints["open"] - reloaded,
                "open_no_action": endpoints["open_no_action"] - reloaded,
                "open_direct": forecast(regress(joint[:, 0], joint[:, -1] - joint[:, 1]), source, positive=False),
                "open_dose_mean": np.tile((joint[:, -1] - joint[:, 1]).mean(0), (len(source), 1)),
                "updated": endpoints["updated"] - middle,
                "updated_direct": forecast(regress(joint[:, 1], joint[:, -1] - joint[:, 1]), middle, positive=False),
                "updated_no_action": endpoints["updated_no_action"] - middle,
            }
            dose_scores[dose] = {key: {
                "endpoint_mse": float(np.mean(observed_fates(p - measured[:, -1]) ** 2)),
                "change_mse": float(np.mean(observed_fates(changes[key] - change_target) ** 2)),
                "division_apoptosis_endpoint_mse": float(np.mean((p[:, 2:4] - measured[:, -1, 2:4]) ** 2)),
                "division_apoptosis_change_mse": float(np.mean((changes[key][:, 2:4] - change_target[:, 2:4]) ** 2))}
                                 for key, p in endpoints.items()}
            profiles[dose] = {"actual": observed_fates(measured[:, -1].mean(0)),
                              **{key: observed_fates(p.mean(0)) for key, p in endpoints.items()}}
        pair_mse = {}
        for a, b in combinations(profiles, 2):
            yes = profiles[a]["actual"] - profiles[b]["actual"]
            pair_mse[f"{a}/{b}"] = {m: float(np.mean((profiles[a][m] - profiles[b][m] - yes) ** 2))
                                    for m in profiles[a] if m != "actual"}
            pair_mse[f"{a}/{b}"]["zero_difference"] = float(np.mean(yes**2))
        folds.append({"held_positions": {a: [data[a][j][0] for j in part[k]] for a, part in parts.items()},
                      "dose_mse": dose_scores, "dose_contrast_mse": pair_mse})
    first = folds[0]["dose_mse"]
    summary = {
        m: {metric.replace("_mse", "_rmse"): float(np.sqrt(np.mean([
            f["dose_mse"][d][m][metric] for d in first for f in folds])))
            for metric in first[next(iter(first))][m]} for m in next(iter(first.values()))}
    contrasts = {
        m: float(np.sqrt(np.mean([p[m] for f in folds for p in f["dose_contrast_mse"].values()])))
        for m in next(iter(folds[0]["dose_contrast_mse"].values()))}
    exposed_contrasts = {
        m: float(np.sqrt(np.mean([scores[m] for f in folds for pair, scores in f["dose_contrast_mse"].items()
                                 if "Control" not in pair])))
        for m in contrasts}
    return {"folds": folds, "dose_counts": {group: len(rows) for group, rows in data.items()},
            "metrics": summary, "between_dose_endpoint_contrast_rmse": contrasts,
            "treated_doses_only_endpoint_contrast_rmse": exposed_contrasts,
            "live_size_threshold_px": AREA_CUT,
            "unit": "imaging positions; public metadata do not identify plates or culture runs"}


if __name__ == "__main__":
    source = json.loads((HERE / "u2os_fate_bags.json").read_text(encoding="utf8"))
    scores = run(datasets(source))
    scores["sha256"] = source["source"]["sha256"]
    (HERE / "u2os_fate_flow_scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in scores.items() if k != "folds"}, indent=2))
