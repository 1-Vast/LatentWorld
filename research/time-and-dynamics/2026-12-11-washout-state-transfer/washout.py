"""Compare exact scalar and coupled transcriptome flow on held washout time."""

import argparse
import csv
import gzip
from itertools import product
import json
from pathlib import Path
import re

import numpy as np


GROUPS = ("WT", "CCCP", "W1H", "W6H")


def read_data(soft, countfile):
    labels = {}
    with gzip.open(soft, "rt", encoding="utf-8") as src:
        for line in src:
            if line.startswith("^SAMPLE = "):
                gsm = line.split("=", 1)[1].strip()
            if line.startswith("!Sample_title = "):
                m = re.search(r"\((WT|CCCP|W1H|W6H)\),\s*Biol\. Rep\. (\d)\s*$", line)
                if not m:
                    raise ValueError(f"Unexpected sample title for {gsm}")
                key = (m[1], int(m[2]))
                if key in labels:
                    raise ValueError(f"Duplicate biological sample label {key}")
                labels[key] = gsm
    pairs = [(group, i) for group, i in product(GROUPS, (1, 2, 3))]
    if set(labels) != set(pairs) or len(set(labels.values())) != 12:
        raise ValueError("Missing or nonunique sample assignments")
    ids = []
    rows = []
    with gzip.open(countfile, "rt", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src, delimiter="\t")
        columns = [f"{g}{i}_count" for g, i in pairs]
        for row in reader:
            ids.append(row["gene_id"])
            rows.append([int(row[key]) for key in columns])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate gene labels in author matrix")
    count = np.array(rows).T
    if (count < 0).any() or (count.sum(1) == 0).any():
        raise ValueError("Invalid author count library")
    x = np.log1p(10000*count/count.sum(1, keepdims=True)).reshape(4, 3, -1)
    return x, np.array(ids), {f"{g}{i}": labels[g, i] for g, i in pairs}


def fit(start, midway, reference):
    z0, z1 = start-reference, midway-reference
    e1 = z0/np.linalg.norm(z0)
    x = float(z1 @ e1)
    residual = z1-x*e1
    y = np.linalg.norm(residual)
    if y == 0:
        raise ValueError("The first two centered observations do not span a plane")
    e2 = residual/y
    theta = np.arctan2(y, x)
    radius = np.linalg.norm(z1)/np.linalg.norm(z0)
    return e1, e2, theta, radius, z1-z0


def advance(state, hours, reference, parameters, model):
    if model == "hold":
        return state.copy()
    if model == "untreated":
        return reference.copy()
    e1, e2, theta, raw_radius, velocity = parameters
    if model == "linear":
        return state+hours*velocity
    radius = raw_radius if model.endswith("unrestricted") else min(1., raw_radius)
    centered = state-reference
    if model.startswith("coupled"):
        x, y = centered @ e1, centered @ e2
        c, s = np.cos(theta*hours), np.sin(theta*hours)
        centered = centered+((c*x-s*y)-x)*e1+((s*x+c*y)-y)*e2
    return reference+radius**hours*centered


def mse(a, b):
    return float(np.mean((a-b)**2))


def run(data, genes, identity, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    replay = 0.0
    for held in product(range(3), repeat=3):
        train = [np.delete(data[t], rep, axis=0) for t, rep in enumerate(held)]
        chosen = np.argsort(-np.concatenate(train).mean(0), kind="stable")[:2048]
        reference, mean0, mean1 = [z[:, chosen].mean(0) for z in train]
        cut = data[1, held[1], chosen]
        actual1 = data[2, held[2], chosen]
        end = data[3][:, chosen]
        change = end.mean(0)-actual1
        p = fit(mean0, mean1, reference)
        agreement = float(p[4] @ change/(np.linalg.norm(p[4])*np.linalg.norm(change)))
        entry = {"held_positions": held, "first_interval_angle_rad": float(p[2]),
                 "first_interval_unrestricted_gain": float(p[3]),
                 "early_late_direction_cosine": agreement, "models": {}}
        arrays = {"held_genes": genes[chosen], "held_endpoints": end, "held_cut": actual1, "origin": cut}
        for model in ("hold", "untreated", "linear", "decay", "decay_unrestricted", "coupled", "coupled_unrestricted"):
            one = advance(cut, 1, reference, p, model)
            forecast = advance(one, 5, reference, p, model)
            updated = advance(actual1, 5, reference, p, model)
            full = advance(cut, 6, reference, p, model)
            replay = max(replay, float(np.max(abs(full-forecast))))
            entry["models"][model] = {"day6h_endpoint_open_mse": mse(end, forecast),
                                      "day6h_endpoint_updated_mse": mse(end, updated),
                                      "late_change_open_mse": mse(change, forecast-one),
                                      "late_change_updated_mse": mse(change, updated-actual1)}
            arrays[model] = np.stack([one, forecast, updated])
        rows.append(entry)
        np.savez_compressed(out/("fold_%d_%d_%d.npz" % held), **arrays)
    if replay > 1e-10:
        raise ValueError("Analytical flow composition failed")
    macro = {}
    for m, scores in rows[0]["models"].items():
        macro[m] = {metric.replace("_mse", "_rmse"): float(np.sqrt(np.mean([
            row["models"][m][metric] for row in rows
        ]))) for metric in scores}
    result = {"samples": identity, "genes": len(genes), "composition_max_error": replay, "aggregate": macro, "folds": rows}
    (out/"scores.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("soft", "matrix", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(*read_data(args.soft, args.matrix), args.out)
