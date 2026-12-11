"""Study-specific, training-anchored clocks for open-loop population RNA forecasts."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


ROUNDS = {
    21: "persistence",
    22: "duration-specific mean increment",
    23: "shared linear propagation",
    24: "direct linear",
    25: "direct radial kernel",
    26: "uniform eligible origins",
    27: "training-frequency eligible origins",
    28: "hard RNA origin",
    29: "soft RNA origin",
    30: "soft RNA origin, sharper",
    31: "soft RNA origin, broader",
    32: "retain separate phase trajectories",
    33: "swap initial RNA phase posterior within duration schedule",
    34: "measured initial phase",
    35: "re-infer phase from predicted midpoint",
}


def fit_map(x, y, kernel, reg):
    center = x.mean(0)
    scale = np.maximum(x.std(0), .05)
    train = (x - center) / scale
    dim = train.shape[1]
    linear = train @ train.T / dim

    def transform(rows):
        q = (rows - center) / scale
        dot = q @ train.T / dim
        if kernel:
            dist = np.mean(q ** 2, axis=1)[:, None] + linear.diagonal() - 2 * dot
            return np.exp(-np.maximum(0., dist) / 2)
        return dot

    target_mean = y.mean(0)
    weights = np.linalg.solve(transform(x) + reg * np.eye(len(x)), y - target_mean)
    return lambda q: target_mean + transform(q) @ weights


def pack(paths, rows):
    indices = np.asarray(paths, int)
    return {k: rows[k][indices[:, 0]] for k in ("x", "origin", "culture", "donor", "traj")} | {
        "d": rows["d"][indices], "target": rows["target"][indices[:, -1]], "indices": indices}


def make_paths(rows, role, steps):
    result = []
    for track in sorted(set(rows["traj"][rows["role"] == role])):
        ids = np.flatnonzero(rows["traj"] == track)
        ids = ids[np.argsort(rows["order"][ids])]
        for i in range(len(ids) + 1 - steps):
            p = ids[i:i+steps]
            if np.all(rows["source_id"][p[1:]] == rows["target_id"][p[:-1]]):
                result.append(p)
    return pack(result, rows)


def pop_mean(archive, endpoint):
    x = archive[endpoint + "_x"]
    valid = archive[endpoint + "_valid"]
    return (x * valid[:, :, None]).sum(1, dtype=np.float64) / valid.sum(1)[:, None]


def score(pred, data):
    mse = ((pred - data["target"]) ** 2).mean(1)
    return {
        "culture_rmse": {c: float(np.sqrt(mse[data["culture"] == c].mean()))
                         for c in np.unique(data["culture"])},
        "pooled_rmse": float(np.sqrt(mse.mean())),
        "donor_macro_rmse": float(np.mean([np.sqrt(mse[data["donor"] == d].mean())
                                          for d in np.unique(data["donor"])])),
        "paths": len(mse),
    }


def swap_phase(mass, donor):
    # Pair unlike RNA-inferred origins without using true stage or endpoint labels.
    order = np.argsort(mass @ np.arange(mass.shape[1]), kind="stable")
    offsets = range(1, len(order))
    shift = min(offsets, key=lambda n: (
        np.sum(donor[order] == donor[np.roll(order, n)]),
        abs(n - len(order) / 2))) if len(order) > 1 else 0
    result = np.empty_like(mass)
    result[order] = mass[np.roll(order, shift)]
    return result


def experiment(rows, study, out, results, arrays):
    train = make_paths(rows, "train", 1)
    x, y, origin, d = train["x"], train["target"], train["origin"], train["d"][:, 0]
    stages = np.unique(origin)
    times = np.unique(d)
    duration_models = {}
    stage_models = {}
    stage_ref = np.stack([x[origin == s].mean(0) for s in stages])
    scale = np.maximum(x.std(0), .05)
    stage_error = ((x - stage_ref[np.searchsorted(stages, origin)]) / scale) ** 2
    temperature = max(.01, .25 * np.median(stage_error.mean(1)))
    support = {(float(s), float(h)): int(np.sum((origin == s) & (d == h)))
               for s in stages for h in times}
    results["training"][study] = {"hours": stages.tolist(), "observed_genes": x.shape[1],
                                  "support": {str(k): v for k, v in support.items()},
                                  "temperature": float(temperature)}
    for h in times:
        ix = d == h
        duration_models[h] = fit_map(x[ix], y[ix] - x[ix], False, .25)
    for (s, h), count in support.items():
        if count:
            ix = (origin == s) & (d == h)
            stage_models[s, h] = fit_map(x[ix], y[ix] - x[ix], False, .25)

    def posterior(q, candidates, freq, mode):
        if mode in (26, 27):
            weights = np.ones(len(freq)) if mode == 26 else freq
            return np.tile(weights / weights.sum(), (len(q), 1))
        dist = (((q[:, None] - stage_ref[np.searchsorted(stages, candidates)]) / scale) ** 2).mean(-1)
        if mode == 28:
            return np.eye(len(candidates))[dist.argmin(1)]
        temp = temperature * {30: .4, 31: 2.5}.get(mode, 1.)
        logmass = -dist / (2 * temp)
        mass = np.exp(logmass - logmass.max(1, keepdims=True))
        return mass / mass.sum(1, keepdims=True)

    for steps in (1, 2):
        train_path = make_paths(rows, "train", steps)
        for role in ("val", "test"):
            data = make_paths(rows, role, steps)
            key = f"{study}_{role}_{steps}"
            arrays[key + "_indices"] = data["indices"]
            arrays[key + "_target"] = data["target"].astype("f4")
            results["results"][key] = {}
            for r in ROUNDS:
                pred = np.empty_like(data["x"])
                phase_correct, ambiguity, evidence_changed = [], [], []
                for schedule in np.unique(data["d"], axis=0):
                    ix = np.all(data["d"] == schedule, axis=1)
                    ix_t = np.all(train_path["d"] == schedule, axis=1)
                    q = data["x"][ix]
                    eligible, counts = np.unique(train_path["origin"][ix_t], return_counts=True)
                    if not len(eligible):
                        raise ValueError(f"unseen duration schedule {schedule}")
                    mass = posterior(q, eligible, counts, r)
                    if r == 33:
                        swapped = swap_phase(mass, data["donor"][ix])
                        evidence_changed.extend((mass.argmax(1) != swapped.argmax(1)).tolist())
                        mass = swapped
                    if r == 34:
                        mass = (eligible == data["origin"][ix, None]).astype(float)
                    phase_correct.extend((eligible[mass.argmax(1)] == data["origin"][ix]).tolist())
                    ambiguity.extend([len(eligible)] * len(q))
                    if r == 21:
                        forecast = q
                    elif r == 22:
                        forecast = q + sum((y[d == h] - x[d == h]).mean(0) for h in schedule)
                    elif r == 23:
                        forecast = q
                        for h in schedule:
                            forecast = forecast + duration_models[h](forecast)
                    elif r in (24, 25):
                        inp, target = train_path["x"][ix_t], train_path["target"][ix_t]
                        direct = fit_map(inp, target - inp, r == 25, .25)
                        forecast = q + direct(q)
                    else:
                        fork = np.repeat(q[:, None], len(eligible), axis=1)
                        elapsed = 0.
                        for j, h in enumerate(schedule):
                            if j and r == 35:
                                mass = posterior(fork[:, 0], eligible + elapsed, counts, 29)
                            fork = np.stack([fork[:, k] + stage_models[s + elapsed, h](fork[:, k])
                                             for k, s in enumerate(eligible)], axis=1)
                            forecast = np.einsum("bs,bsg->bg", mass, fork)
                            if r in (29, 30, 31, 35):
                                fork = np.repeat(forecast[:, None], len(eligible), axis=1)
                            elapsed += h
                    pred[ix] = forecast
                record = score(pred, data)
                if r >= 26:
                    record.update(initial_stage_accuracy=float(np.mean(phase_correct)),
                                  schedule_ambiguous_fraction=float(np.mean(np.array(ambiguity) > 1)))
                if evidence_changed:
                    record["swapped_argmax_changed"] = float(np.mean(evidence_changed))
                results["results"][key][str(r)] = record
                arrays[f"{key}_r{r}"] = pred.astype("f4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("edges", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    results = {"rounds": ROUNDS, "training": {}, "results": {},
               "source_sha256": hashlib.sha256(args.edges.read_bytes()).hexdigest()}
    arrays = {}
    with np.load(args.edges, allow_pickle=False) as archive:
        x, y = pop_mean(archive, "source"), pop_mean(archive, "target")
        ids = archive["source_dataset_id"]
        for study in np.unique(ids):
            keep = ids == study
            genes = archive["source_observed"][keep].all(0) & archive["target_observed"][keep].all(0)
            rows = {k: archive[name][keep] for k, name in {
                "traj": "trajectory_id", "role": "split", "culture": "group_id",
                "donor": "source_canonical_donor_id", "d": "elapsed_hours",
                "origin": "source_time_hours", "order": "step_index",
                "source_id": "source_id", "target_id": "target_id"}.items()}
            rows.update(x=x[keep][:, genes], target=y[keep][:, genes])
            arrays[study + "_global_edge_indices"] = np.where(keep)[0]
            arrays[study + "_gene_indices"] = np.where(genes)[0]
            experiment(rows, study, args.output, results, arrays)
    results["seconds"] = time.monotonic() - start
    np.savez_compressed(args.output / "predictions.npz", **arrays)
    (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
