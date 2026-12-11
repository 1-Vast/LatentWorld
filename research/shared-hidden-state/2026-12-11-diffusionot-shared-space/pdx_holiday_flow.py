"""Leave each PDX patient out, forecasting the two assayed RNA suffixes."""
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri


HERE = Path(__file__).resolve().parent
READOUTS = ("T", "U")
FLOOR = 1e-4


def rows(patients, scope):
    for patient, data in patients.items():
        for cut, panel in data["panels"].items():
            start, mid, t, u = [data["bags"][key] for key in panel["keys"]]
            if scope == "population":
                yield patient, cut, "*", [record["population"] for record in (start, mid, t, u)]
            else:
                common = set.intersection(*(set(record["clones"]) for record in (start, mid, t, u)))
                for tag in sorted(common):
                    bags = [record["clones"][tag] for record in (start, mid, t, u)]
                    if min(bag["all"]["n"] for bag in bags) >= 5:
                        yield patient, cut, tag, bags


def patient_weights(ids):
    groups, count = np.unique(ids, return_counts=True)
    per = dict(zip(groups, count))
    return np.array([1 / per[k] for k in ids]) / len(groups)


def state(data):
    return np.array([data["mean"], data["var"]])


def learned_map(edges):
    patients, starts, ends = zip(*edges)
    w = patient_weights(patients)[:, None]
    x, vx = np.stack(starts).transpose(1, 0, 2)
    y, vy = np.stack(ends).transpose(1, 0, 2)
    xbar, ybar = (w * x).sum(0), (w * y).sum(0)
    prior = .02 * (w * (vx + vy)).sum(0) + FLOOR
    slope = np.clip(((w * (x - xbar) * (y - ybar)).sum(0) + prior) /
                    ((w * (x - xbar) ** 2).sum(0) + prior), .1, 1.25)
    offset = ybar - slope * xbar
    diffusion = np.maximum((w * (vy - slope ** 2 * vx)).sum(0), 0)
    return offset, slope, diffusion


def apply(model, source, diffusion):
    offset, slope, variance = model
    m, v = source
    return np.array([offset + slope * m, slope ** 2 * v + diffusion * variance])


def checkpoint(data):
    return np.frombuffer(data.tobytes(), dtype=data.dtype).reshape(data.shape)


def features(source):
    m, v = source
    return np.r_[m, np.log(v + FLOOR)]


def ridge(x, y, w):
    f = np.stack(x)
    y = np.stack(y)
    fmean = w @ f
    ymean = np.tensordot(w, y, axes=1)
    scale = np.maximum(np.sqrt(w @ (f - fmean) ** 2), .05)
    z = (f - fmean) / scale
    tgt = (y - ymean).reshape(len(z), -1)
    coef = np.linalg.solve(z.T @ (w[:, None] * z) + .5 * np.eye(z.shape[1]),
                           z.T @ (w[:, None] * tgt))

    def predict(future):
        pred = ((future - fmean) / scale @ coef).reshape(ymean.shape) + ymean
        return pred

    return predict


def readout(source, probits):
    mean, var = source
    return np.maximum(mean[:, None] + np.sqrt(var)[:, None] * probits, 0)


def build_fit(training):
    these = [(patient, bag) for patient, _, _, bag in training]
    pats = [p for p, _ in these]
    inputs = [state(bags[0]["all"]) for _, bags in these]
    mids = [state(bags[1]["all"]) for _, bags in these]
    end = {a: [state(bags[2 + k]["all"]) for _, bags in these] for k, a in enumerate(READOUTS)}
    first = list(zip(pats, inputs, mids))
    follow = {a: list(zip(pats, mids, end[a])) for a in READOUTS}
    maps = {"T": learned_map(first + follow["T"]), "U": learned_map(follow["U"]),
            "pooled": learned_map(follow["T"] + follow["U"])}
    w = patient_weights(pats)
    direct = {}
    for a, bi in zip(READOUTS, (2, 3)):
        end_quantiles = [np.array(bags[bi]["all"]["quantiles"]) for _, bags in these]
        mid_quantiles = [np.array(bags[1]["all"]["quantiles"]) for _, bags in these]
        target_change = [y - mid for y, mid in zip(end_quantiles, mid_quantiles)]
        x = [features(s) for s in inputs]
        direct["open", a] = (ridge(x, end_quantiles, w), ridge(x, target_change, w))
        indices = [i for i, (_, bags) in enumerate(these) if "update" in bags[1]]
        measured = [features(state(these[i][1][1]["update"])) for i in indices]
        observed_target = [end_quantiles[i] for i in indices]
        observed_change = [end_quantiles[i] - np.array(these[i][1][1]["score"]["quantiles"]) for i in indices]
        update_w = patient_weights([pats[i] for i in indices])
        direct["updated", a] = (ridge(measured, observed_target, update_w),
                                ridge(measured, observed_change, update_w))
    contrasts = np.stack([
        np.array(bags[2]["all"]["quantiles"]) - np.array(bags[3]["all"]["quantiles"])
        for _, bags in these])
    contrast = np.tensordot(w, contrasts, axes=1)
    direct_branch = ridge([features(s) for s in inputs], contrasts, w)
    return maps, direct, contrast, direct_branch


def predict(start, update, fit, probits):
    maps, direct, contrast, direct_branch = fit
    s0 = state(start)
    models = {}
    for stochastic in (False, True):
        m = checkpoint(apply(maps["T"], s0, stochastic))
        name = "open_random" if stochastic else "open_deterministic"
        qmid = readout(m, probits)
        models[name] = (qmid, [readout(apply(maps[a], m, stochastic), probits) for a in READOUTS])
        if stochastic:
            models["open_no_action"] = (qmid, [readout(apply(maps["pooled"], m, True), probits)] * 2)
            models["open_skip"] = (readout(s0, probits),
                                   [readout(apply(maps[a], s0, True), probits) for a in READOUTS])
    initial_q = np.array(start["quantiles"])
    budget_sources = {"open": s0}
    if update is not None:
        observed = checkpoint(state(update))
        observed_q = np.array(update["quantiles"])
        budget_sources["updated"] = observed
        for noise in (False, True):
            name = "updated_random" if noise else "updated_deterministic"
            models[name] = (observed_q, [readout(apply(maps[a], observed, noise), probits) for a in READOUTS])
    for budget, source in budget_sources.items():
        x = features(source)
        endpoints = [np.maximum(np.sort(direct[budget, a][0](x), axis=1), 0) for a in READOUTS]
        changes = [direct[budget, a][1](x) for a in READOUTS]
        models[budget + "_direct"] = (None, endpoints, changes)
    models["open_persistence"] = (initial_q, [initial_q, initial_q])
    return models, contrast, direct_branch(features(s0))


def score(bags, fit, probits, update):
    initial, middle, *ends = bags
    observed = middle.get("update") if update else None
    q1 = np.array(middle["score" if update else "all"]["quantiles"])
    target = np.stack([item["all"]["quantiles"] for item in ends])
    forecasts, contrast, direct_branch = predict(initial["all"], observed, fit, probits)
    actual_change = target - q1
    pairs, residuals = {}, {}
    for name, (m, end, *change) in forecasts.items():
        end = np.stack(end)
        pred_change = np.stack(change[0]) if change else end - m
        residuals[name] = (end[0] - end[1]) - (target[0] - target[1])
        pairs[name] = {
            "endpoint_mse": float(np.mean((end - target) ** 2)),
            "change_mse": float(np.mean((pred_change - actual_change) ** 2)),
            "branch_mse": float(np.mean(residuals[name] ** 2)),
        }
        if m is not None:
            pairs[name]["midpoint_mse"] = float(np.mean((m - q1) ** 2))
    for name, candidate in (("training_average_branch", contrast), ("open_direct_branch", direct_branch)):
        residuals[name] = candidate - (target[0] - target[1])
        pairs[name] = {"branch_mse": float(np.mean(residuals[name] ** 2))}
    return pairs, residuals


def aggregate(per_unit):
    tables = [entry["metrics"] for entry in per_unit]
    return {
        model: {metric: float(np.mean([row[model][metric] for row in tables])) for metric in metrics}
        for model, metrics in tables[0].items()
    }


def balance(per_unit, col):
    return [{"key": unit, "metrics": aggregate([r for r in per_unit if r[col] == unit])}
            for unit in sorted({r[col] for r in per_unit})]


def clone_centered(records):
    panels = [candidate for candidate in records.values() if len(candidate) >= 2]
    if not panels:
        return {}
    scores = []
    for panel in panels:
        errors = {}
        for model in panel[0]:
            residual = np.stack([unit[model] for unit in panel])
            errors[model] = {"centered_branch_mse": float(np.mean((residual - residual.mean(0)) ** 2))}
        scores.append({"metrics": errors})
    return {"panels": len(panels), "metrics": aggregate(scores)}


def evaluate(data):
    patients = data["patients"]
    probits = ndtri(data["quantiles"])
    schemes = {}
    for scope in ("population", "clone"):
        all_rows = list(rows(patients, scope))
        for update in (False, True):
            folds = {}
            for held in patients:
                training = [r for r in all_rows if r[0] != held]
                fit = build_fit(training)
                reports, by_cut = [], {}
                for patient, cut, lineage, bags in all_rows:
                    if patient != held or (update and "score" not in bags[1]):
                        continue
                    metrics, residuals = score(bags, fit, probits, update)
                    reports.append({"cut": cut, "clone": lineage, "metrics": metrics})
                    by_cut.setdefault(cut, []).append(residuals)
                if reports:
                    folds[held] = {"units": reports, "training_rows": len(training),
                                   "metrics": aggregate(balance(reports, "cut"))}
                    if scope == "clone":
                        folds[held]["centered"] = clone_centered(by_cut)
            avg = aggregate(list(folds.values()))
            summary = {k: {m.replace("_mse", "_rmse"): float(np.sqrt(v)) for m, v in values.items()}
                       for k, values in avg.items()}
            centered = [f["centered"] for f in folds.values() if f.get("centered")]
            table = {"summary": summary, "patients": folds}
            if centered:
                table["centered_branch_rmse"] = {
                    name: float(np.sqrt(value["centered_branch_mse"]))
                    for name, value in aggregate(centered).items()}
            schemes[scope + ("_update" if update else "_open")] = table
    return schemes


def main():
    data = json.loads((HERE / "pdx_holiday_rna_bags.json").read_text())
    scores = evaluate(data)
    record = {"source_tree": data["author_tree"], "programs": data["programs"], "schemes": scores}
    (HERE / "pdx_holiday_flow_scores.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf8")
    for name, result in scores.items():
        print(name, {p: len(v["units"]) for p, v in result["patients"].items()})
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
