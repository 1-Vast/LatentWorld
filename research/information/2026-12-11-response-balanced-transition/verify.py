"""Check archived branch rollouts and independently recompute the reported scores."""

import argparse
import csv
import json
from math import exp, sqrt
from pathlib import Path

import numpy as np

from landscape import DAYS, ROUTES, get, samples
from replay import histograms


def uniformize(q):
    rate = max(-q.diagonal())
    matrix = np.eye(len(q)) + q / rate
    term = exp(-rate) * np.eye(len(q))
    total = term.copy()
    for i in range(1, 150):
        term = term @ matrix * (rate / i)
        total += term
    return total


def verify(path, data):
    summary = json.loads((path / "scores.json").read_text())
    records = []
    checks = []

    def equal(a, b):
        diff = float(np.max(np.abs(a - b)))
        assert diff < 1e-9, diff
        checks.append(diff)

    atoms = np.arange(16)
    bits = (atoms[:, None] >> np.arange(4)) & 1
    primary = np.eye(4)[atoms % 4]
    holdout = bits[:, [0, 1, 2]] * bits[:, [2, 3, 3]]
    for fold, scores in summary.items():
        actions = [int(fold[-1]), int(fold[-2])]
        with np.load(path / (fold + ".npz")) as saved:
            day, _ = fold.split("_")
            source = next(d for d in DAYS if d != day)
            hist = histograms(data, saved["thresholds"])
            rows = [r for r in ROUTES if r[1] == actions[0] and r != tuple(reversed(actions))]
            design = np.stack([get(hist, source, 4, route, rep) for route in rows for rep in "AB"])
            projector = np.linalg.pinv(design) @ design
            records.append((fold, "source", "held_suffix", "D4_training_matrix_rank",
                            np.linalg.matrix_rank(design)))
            p = [uniformize(q) for q in saved["q"]]
            p4 = [uniformize(q) for q in saved["q4"]]
            for q, m in zip(saved["q"], p):
                equal(q.sum(1), 0)
                equal(m.sum(1), 1)
                equal(np.min(m), max(0, np.min(m)))
                equal(m @ m, uniformize(2 * q))
            for mode in ("open", "observed"):
                models = scores["rows"]["A_" + mode]
                for model in models:
                    measures = []
                    for rep in "AB":
                        prefix = f"{rep}_{mode}"
                        score = scores["rows"][prefix][model]
                        query = saved["features_D4"]
                        truth = saved[prefix + "_truth"]
                        forecast = saved[f"{prefix}_{model}"]
                        pooled = not model == "four"
                        if not pooled:
                            truth = truth @ primary
                        readers = {"primary": primary if pooled else np.eye(4)}
                        if pooled:
                            readers["held"] = holdout
                        equal(forecast.sum(axis=-1), 1)
                        positive = np.min(forecast)
                        equal(positive, max(0, positive))
                        dense = saved[prefix + "_dense"]
                        root = f"{prefix}_{model if model != 'dense' else 'dense0'}_cut"
                        metrics = {}
                        if root + "_index" in saved:
                            idx, w = saved[root + "_index"], saved[root + "_weight"]
                            equal(w.sum(), 1)
                            assert len(idx) == len(set(idx))
                            equal(min(w), max(0, min(w)))
                            base = saved[prefix + "_dense0_cut_weight"]
                            displacement = np.bincount(idx, weights=w, minlength=16) - base
                            metrics["D4_max_query_error"] = float(np.max(np.abs(displacement @ query)))
                            if model != "dense":
                                residual = displacement - projector @ displacement
                                metrics["D4_null_fraction"] = float(np.linalg.norm(residual) /
                                                                    np.linalg.norm(displacement))
                            if model.startswith(("mean", "balanced")):
                                budget = model[-1]
                                equal(idx, saved[f"{prefix}_mean{budget}_cut_index"])
                            if model == "dense":
                                for side, action in enumerate(actions):
                                    equal(forecast[side, 0], w @ p[action][idx])
                            for side, action in enumerate(actions):
                                equal(forecast[side, 1], forecast[side, 0] @ p[action])
                        if not pooled:
                            for side, action in enumerate(actions):
                                equal(forecast[side, 1], forecast[side, 0] @ p4[action])

                        contrast = (forecast[0] - forecast[1]) - (truth[0] - truth[1])
                        changes = (forecast[0, 1] - forecast[0, 0]) - (truth[0, 1] - truth[0, 0])
                        for group, reader in readers.items():
                            delta = contrast @ reader
                            values = {"branch": np.mean(delta**2), "D6_branch": np.mean(delta[-1]**2),
                                      "D5_to_D6": np.mean((changes @ reader)**2)}
                            for metric, value in values.items():
                                equal(value, score[group][metric])
                                metrics[group + "_" + metric] = float(value)
                            observed = score[group]["from_cut_change"]
                            if observed is not None:
                                metrics[group + "_from_cut_change"] = observed
                        if pooled:
                            gap = ((forecast[0] - forecast[1]) - (dense[0] - dense[1])) @ primary
                            equal(np.mean(gap**2), score["dense_gap"])
                            metrics["dense_gap"] = score["dense_gap"]
                        measures.append(metrics)
                    for metric in measures[0]:
                        average = sum(row[metric] for row in measures) / len(measures)
                        value = average if metric.startswith("D4_") else sqrt(average)
                        records.append((fold, mode, model, metric, value))
    return records, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    data, _ = samples(args.source)
    rows, checks = verify(args.directory, data)
    with (args.directory / "RESULTS.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date_and_held_route", "mode", "model", "metric", "value"])
        writer.writerows(rows)
    receipt = {"numerical_checks": len(checks), "max_absolute_error": max(checks)}
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
