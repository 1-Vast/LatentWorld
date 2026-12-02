"""Fit and freeze contrast corrections on sci-Plex; score archived observations on the server."""
import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from data_panels import development, external, two_active

HERE = Path(__file__).resolve().parent
SERVER = Path("/root/autodl-tmp")
STAGE = SERVER / "lcw_time_core_ba8d2e46/project/research/2026-12-02-staged-world/drug"
ROUNDS = (
    "global_gain", "mean_residual", "gene_gain", "rms_gain", "response_pc_1_3",
    "response_pc_4_8", "state_pc_1_3", "gene_state_interaction", "asymmetric_gain",
    "response_kernel", "soft_threshold", "alignment_gain", "state_kernel",
    "bilinear_scores", "median_residual",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def subset(panel, mask):
    return {k: v[mask] for k, v in panel.items()}


def weights(groups):
    _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / counts[ids]
    return w / w.sum()


def scalar(x, y, w):
    return np.sum(w[:, None] * x * y) / max(np.sum(w[:, None] * x * x), 1e-15)


def fit_pc(x, w):
    center = w @ x
    _, s, vt = np.linalg.svd(np.sqrt(w[:, None]) * (x - center), full_matrices=False)
    return center, vt[:8].T / np.maximum(s[:8], 1e-7)


def pcs(x, model):
    center, basis = model
    return np.clip((x - center) @ basis, -4.0, 4.0)


def distances(x, centers):
    return np.maximum((x*x).sum(1)[:, None] + (centers*centers).sum(1) - 2*x@centers.T, 0.0)


def kernel_model(x, w):
    # Start at the observed point nearest the group-balanced mean, then farthest-first.
    indices = [np.argmin(distances(x, (w @ x)[None])[:, 0])]
    nearest = distances(x, x[indices])[:, 0]
    for _ in range(7):
        index = np.argmax(nearest)
        indices.append(index)
        nearest = np.minimum(nearest, distances(x, x[index:index+1])[:, 0])
    centers = x[indices]
    bandwidth = max(float(np.median(distances(x, centers))), 1e-10)
    return centers, bandwidth


def features(name, data, pred, model):
    raw = data["raw"].astype(float)
    state = data["state"].astype(float)
    if name in ("global_gain", "gene_gain"):
        return raw
    if name == "rms_gain":
        return raw * np.clip(np.sqrt((raw*raw).mean(1)) / model["scale"] - 1, -1, 2)[:, None]
    if name.startswith("response_pc"):
        scores = pcs(raw, model["pc"])
        return scores[:, :3] if name.endswith("1_3") else scores[:, 3:8]
    if name == "state_pc_1_3":
        return pcs(state, model["pc"])[:, :3]
    if name == "gene_state_interaction":
        return raw * np.clip(state - model["state_mean"], -2, 2)
    if name == "asymmetric_gain":
        return abs(raw)
    if name.endswith("kernel"):
        x = raw if name == "response_kernel" else state
        centers, bandwidth = model["kernel"]
        return np.exp(-distances(x, centers) / bandwidth) - model["feature_mean"]
    if name == "soft_threshold":
        # Difference between a soft-thresholded predictor and its unthresholded value.
        return -np.sign(pred) * np.minimum(abs(pred), model["threshold"])
    if name == "alignment_gain":
        dot = (raw*state).sum(1)
        cosine = dot / np.maximum(np.linalg.norm(raw, axis=1)*np.linalg.norm(state, axis=1), 1e-12)
        return raw * cosine[:, None]
    if name == "bilinear_scores":
        a, b = pcs(raw, model["raw_pc"])[:, :3], pcs(state, model["state_pc"])[:, :3]
        return (a[:, :, None] * b[:, None, :]).reshape(len(a), 9)
    raise ValueError(name)


GLOBAL = {"global_gain", "rms_gain", "soft_threshold", "alignment_gain"}
DIAGONAL = {"gene_gain", "gene_state_interaction", "asymmetric_gain"}


def fit_step(name, data, pred, w):
    raw, state = data["raw"].astype(float), data["state"].astype(float)
    residual = data["truth"] - pred
    model = dict(name=name)
    if name == "mean_residual":
        model["offset"] = w @ residual
    elif name == "median_residual":
        order = np.argsort(residual, axis=0, kind="stable")
        med = (w[order].cumsum(axis=0) >= .5).argmax(axis=0)
        model["offset"] = residual[order[med, np.arange(residual.shape[1])], np.arange(residual.shape[1])]
    else:
        if name == "rms_gain":
            model["scale"] = max(float(w @ np.sqrt(np.mean(raw**2, axis=1))), 1e-9)
        if name.startswith("response_pc") or name == "state_pc_1_3":
            model["pc"] = fit_pc(state if name.startswith("state") else raw, w)
        if name == "gene_state_interaction":
            model["state_mean"] = w @ state
        if name.endswith("kernel"):
            x = raw if name == "response_kernel" else state
            centers, bandwidth = kernel_model(x, w)
            model["kernel"] = centers, bandwidth
            model["feature_mean"] = w @ np.exp(-distances(x, centers)/bandwidth)
        if name == "soft_threshold":
            model["threshold"] = .5 * (w @ abs(pred))
        if name == "bilinear_scores":
            model["raw_pc"], model["state_pc"] = fit_pc(raw, w), fit_pc(state, w)
        x = features(name, data, pred, model)
        if name in GLOBAL:
            model["coef"] = np.clip(scalar(x, residual, w), -2, 2)
        elif name in DIAGONAL:
            denominator = w @ (x*x)
            model["coef"] = (w @ (x*residual)) / (denominator + .5*denominator.mean() + 1e-12)
        else:
            gram = (x.T*w) @ x
            penalty = max(.25 * np.trace(gram)/len(gram), 1e-8)
            model["coef"] = np.linalg.solve(gram + np.eye(len(gram))*penalty, (x.T*w) @ residual)
    return model


def step(data, pred, model):
    name = model["name"]
    if "offset" in model:
        return pred + model["offset"]
    x = features(name, data, pred, model)
    delta = x * model["coef"] if name in GLOBAL | DIAGONAL else x @ model["coef"]
    return pred + delta


def forecast(data, models):
    pred = data["raw"].astype(float)
    for model in models:
        pred = step(data, pred, model)
    return pred


def row_metrics(pred, y):
    pred, y = np.asarray(pred, dtype=float), np.asarray(y, dtype=float)
    def similarity(a, b):
        return (a*b).sum(1) / np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-12)
    return dict(rmse=np.sqrt(np.mean((pred-y)**2, axis=1)), cosine=similarity(pred, y),
                pearson=similarity(pred-pred.mean(1, keepdims=True), y-y.mean(1, keepdims=True)),
                truth_rms=np.sqrt(np.mean(y*y, axis=1)), pred_rms=np.sqrt(np.mean(pred*pred, axis=1)))


def metrics(pred, data, show_ids=False):
    vals = row_metrics(pred, data["truth"])
    w, group = weights(data["group"]), data["group"]
    out = {k: float(w @ v) for k, v in vals.items()}
    out["degenerate_cosine_rows"] = int(np.count_nonzero((vals["pred_rms"] < 1e-12) | (vals["truth_rms"] < 1e-12)))
    if show_ids:
        out["by_id"] = {str(g): {k: float(v[group==g].mean()) for k, v in vals.items()} for g in np.unique(group)}
    return out


def paired_index(data):
    peers = np.full(len(data["context"]), -1, dtype=int)
    for context in np.unique(data["context"]):
        ix = np.flatnonzero(data["context"] == context)
        if len(ix) != 2 or len(set(data["rep"][ix])) != 2:
            raise ValueError(f"Expected exactly two portable replicate measurements for {context}")
        peers[ix] = ix[::-1]
    return peers


def direct_features(data):
    base, action = data["base"].astype(float), data["action"].astype(float)
    return np.column_stack((base, action, base*action[:, -3, None], base*action[:, -1, None]))


def ridge_predict(data, ridge):
    x = (direct_features(data)-ridge["center"])/ridge["scale"]
    return x @ ridge["coef"] + ridge["mean"]


def fit_direct(fit, dev, w, mean):
    x = direct_features(fit)
    center = w @ x
    scale = np.sqrt(w @ ((x-center)**2))
    # A descriptor constant among fit drugs has no identifiable coefficient.
    scale[scale < 1e-7] = 1
    x = (x-center)/scale
    gram = (x.T*w) @ x
    cross = (x.T*w) @ (fit["truth"]-mean)
    candidates = []
    for alpha in (.1, 1., 10.):
        model = dict(center=center, scale=scale, mean=mean, alpha=alpha,
                     coef=np.linalg.solve(gram+np.eye(len(gram))*alpha, cross))
        candidates.append((metrics(ridge_predict(dev, model), dev)["rmse"], model))
    return min(candidates, key=lambda pair: pair[0])[1]


def evaluate(split, data, models, mean, ridge, gains, scores, arrays):
    show_ids = split == "external"
    selected = forecast(data, models)
    direct = {**data, "raw": data["direct"], "state": data["base"]}
    forecasts = dict(zero=np.zeros_like(selected), historical=data["raw"], direct=data["direct"],
                     fit_mean=np.broadcast_to(mean, selected.shape), selected=selected, negated_selected=-selected,
                     selected_direct=forecast(direct, models))
    forecasts["direct_ridge"] = ridge_predict(data, ridge)
    if split == "external":
        for mode, raw_key, state_key in (("restart", "raw_restart", "middle"), ("swapped", "raw_swapped", "swapped_state")):
            forecasts["historical_"+mode] = data[raw_key]
            forecasts["selected_"+mode] = forecast({**data, "raw": data[raw_key], "state": data[state_key]}, models)
    if split == "two_active":
        upper = {**data, "raw": data["raw_upper"], "action": data["action_upper"]}
        lower = {**data, "raw": data["raw_lower"], "action": data["action_lower"]}
        forecasts["applied_to_difference"] = selected
        selected = forecast(upper, models) - forecast(lower, models)
        forecasts["selected"] = selected
        forecasts["negated_selected"] = -selected
        forecasts["selected_direct"] = selected
        forecasts["fit_mean"] = np.zeros_like(selected)
        forecasts["direct_ridge"] = ridge_predict(upper, ridge) - ridge_predict(lower, ridge)
        reversed_data = {**data, "raw": -data["raw"]}
        defect = forecasts["applied_to_difference"] + forecast(reversed_data, models)
        scores["two_active_raw_difference_swap_defect_rms"] = float(np.sqrt(np.mean(defect**2)))
    twin = paired_index(data)
    other = data["truth"][twin]
    forecasts_s = dict(other_number=other, selected=selected,
                       calibrated_support=selected + gains["selected"]*(other-selected[twin]),
                       shrunk_other_number=gains["other"]*other,
                       mean_support=forecasts["fit_mean"] + gains["mean"]*(other-forecasts["fit_mean"][twin]),
                       ridge_support=forecasts["direct_ridge"] + gains["ridge"]*(other-forecasts["direct_ridge"][twin]))
    for suffix, panel in (("", forecasts), ("_support", forecasts_s)):
        name = split + suffix
        scores[name] = {k: metrics(v, data, show_ids) for k, v in panel.items()}
        for k, v in panel.items():
            arrays[name+"_p_"+k] = v
    if split == "test":
        comparisons = {}
        for key in ("historical", "zero", "direct_ridge", "fit_mean"):
            delta = row_metrics(selected, data["truth"])["rmse"] - row_metrics(forecasts[key], data["truth"])["rmse"]
            parent_deltas = np.array([delta[data["group"] == g].mean() for g in np.unique(data["group"])])
            boot = np.random.default_rng(1701).choice(parent_deltas, (2000, len(parent_deltas))).mean(1)
            comparisons[key] = dict(mean=float(parent_deltas.mean()), limits=np.quantile(boot, [.025,.975]).tolist(),
                                    parents_improved=int(np.count_nonzero(parent_deltas < 0)))
        scores["test_selected_minus_comparator"] = comparisons
    for k in ("truth", "group", "context", "rep"):
        arrays[split+"_"+k] = data[k]
    scores[split+"_counts"] = dict(rows=len(selected), groups=len(np.unique(data["group"])),
                                   contexts=len(np.unique(data["context"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    server = SERVER.resolve()
    if not SERVER.is_dir() or not all(p.resolve().is_relative_to(server) for p in (args.out, args.stage)):
        raise RuntimeError("Supply stage and output directories on the authorized /root/autodl-tmp server")
    args.out.mkdir(parents=True, exist_ok=True)
    data = development(args.stage)
    parents = sorted(set(data["group"]), key=lambda k: hashlib.sha256(("branch-contrast-v1/"+str(k)).encode()).digest())
    if len(parents) != 48:
        raise ValueError(f"Expected the 48 excluded eligible parents, observed {len(parents)}")
    groups = {"fit": parents[:26], "dev": parents[26:37], "test": parents[37:]}
    fit, dev = (subset(data, np.isin(data["group"], groups[s])) for s in ("fit", "dev"))
    w = weights(fit["group"])
    fit_pred, dev_pred = fit["raw"].astype(float), dev["raw"].astype(float)
    best = metrics(dev_pred, dev)["rmse"]
    initial = best
    models, rounds = [], []
    for i, name in enumerate(ROUNDS, 1):
        proposal = fit_step(name, fit, fit_pred, w)
        fit_new, dev_new = step(fit, fit_pred, proposal), step(dev, dev_pred, proposal)
        change = float(np.sqrt(np.mean((fit_new-fit_pred)**2)))
        candidate = metrics(dev_new, dev)
        before = best
        accept = candidate["rmse"] < best - 1e-8
        if accept:
            models.append(proposal)
            fit_pred, dev_pred, best = fit_new, dev_new, candidate["rmse"]
        rounds.append(dict(round=i, name=name, prior_dev_rmse=before, candidate=candidate,
                           accepted=accept, retained_dev_rmse=best, fit_rmse=metrics(fit_new, fit)["rmse"],
                           fit_change_rms=change))
    twin = paired_index(fit)
    fit_resid = fit["truth"] - fit_pred
    mean = w @ fit["truth"]
    ridge = fit_direct(fit, dev, w, mean)
    ridge_resid = fit["truth"] - ridge_predict(fit, ridge)
    gains = {k: float(np.clip(scalar(r[twin], r, w), 0, 1)) for k, r in
             (("selected", fit_resid), ("other", fit["truth"]), ("mean", fit["truth"]-mean), ("ridge", ridge_resid))}
    support_gain = gains["selected"]
    state = dict(models=models, mean_contrast=mean, direct_ridge=ridge, support_gain=support_gain, gains=gains)
    weights_path = args.out / "calibration.pkl"
    weights_path.write_bytes(pickle.dumps(state, protocol=4))
    split_payload = {k: list(map(str, v)) for k, v in groups.items()}
    save_json(args.out / "parents.json", split_payload)
    meta = dict(protocol_sha256=digest(HERE/"PROTOCOL.md"), code_sha256=digest(HERE/"run.py"),
                panel_code_sha256=digest(HERE/"data_panels.py"), parent_split_sha256=digest(args.out/"parents.json"),
                archive_sha256=digest(args.stage/"panel.npz"), historical_weight_sha256=digest(args.stage/"fold0-transfer.pt"),
                model_sha256=digest(weights_path), prior_dev_rmse=initial, rounds=rounds,
                selected=[m["name"] for m in models], support_gain=support_gain, support_gains=gains, direct_ridge_alpha=ridge["alpha"],
                split_counts={k: dict(parents=len(v), rows=int(np.isin(data["group"], v).sum())) for k,v in groups.items()})
    save_json(args.out / "freeze.json", meta)
    # From here on all models and tuning parameters are frozen on disk.
    scores, arrays = {}, {}
    test = subset(data, np.isin(data["group"], groups["test"]))
    evaluate("test", test, models, mean, ridge, gains, scores, arrays)
    challenge = two_active(args.stage, groups["test"])
    evaluate("two_active", challenge, models, mean, ridge, gains, scores, arrays)
    scores["two_active_counts"]["parents"] = len(set(challenge["positive_drug"]) | set(challenge["negative_drug"]))
    evaluate("external", external(args.stage), models, mean, ridge, gains, scores, arrays)
    np.savez_compressed(args.out / "forecasts.npz", **arrays)
    scores.update(freeze_sha256=digest(args.out/"freeze.json"), forecasts_sha256=digest(args.out/"forecasts.npz"))
    save_json(args.out / "scores.json", scores)
    print(json.dumps({"selected": meta["selected"], "support_gain": support_gain,
                      "external_rmse": {k:v["rmse"] for k,v in scores["external"].items()}}), flush=True)


if __name__ == "__main__":
    main()
