"""Recheck the held-design witnesses, exact counterexamples, and every ridge score."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def check_witness(w):
    gaps = {}
    for key in ("absolute", "pairwise"):
        matrix = np.array(w[f"unit_{key}_matrix"])
        singular = np.linalg.svd(matrix, compute_uv=False)
        design = np.array(w[f"{key}_train"])
        np.testing.assert_allclose(singular, [1, 0, 0], atol=1e-10)
        np.testing.assert_allclose(design @ matrix.ravel(), 0, atol=1e-10)
        gap = np.array(w["query"]) @ matrix.ravel()
        np.testing.assert_allclose(gap, w["absolute_gap" if key == "absolute" else "relative_gap"])
        gaps[key] = gap
    design = np.array(w["unrestricted_train"])
    query = np.array(w["unrestricted_query"])
    fit = np.linalg.lstsq(design.T, query, rcond=1e-9)[0]
    ortho = query - fit @ design
    np.testing.assert_allclose(ortho / np.linalg.norm(ortho), w["unrestricted_null"], atol=1e-10)
    return gaps


def exact_examples():
    # Square vertices in row-major order. Each tensor is a wire along one edge.
    wire_h, wire_v = (np.zeros((2, 2, 2, 2)) for _ in range(2))
    for i in range(2):
        wire_h[i, i, 0, 0] = wire_v[i, 0, i, 0] = 1
    direct_sum = np.zeros((4, 4, 4, 4))
    direct_sum[:2, :2, :2, :2] = wire_h
    direct_sum[2:, 2:, 2:, 2:] = wire_v
    ranks = []
    for tensor in (wire_h, wire_v, direct_sum):
        ranks.append(
            [
                int(np.linalg.matrix_rank(tensor.transpose(p).reshape(tensor.shape[0] ** 2, -1)))
                for p in ((0, 2, 1, 3), (0, 1, 2, 3))
            ]
        )
    assert ranks == [[2, 1], [1, 2], [3, 3]]
    reference = np.array([[1.0, 0.0], [2.0, 0.0]])
    step_a = np.array([[1.0, 1.0], [0.0, 1.0]])
    step_b0, step_b1 = np.eye(2), np.array([[1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_equal(reference @ step_b0, reference @ step_b1)
    after_a = reference[0] @ step_a
    reused = [after_a @ step_b for step_b in (step_b0, step_b1)]
    assert np.linalg.norm(reused[0] - reused[1]) == 1.0
    q = np.array([100.0, 100.0])
    design = np.eye(2)
    rho_full = np.linalg.norm(q - q @ np.linalg.pinv(design) @ design) / np.linalg.norm(q)
    assert rho_full == 0.0
    return dict(
        cut_ranks=ranks,
        two_step_outputs=[v.tolist() for v in reused],
        unsupported_distance_full_rank=float(rho_full),
        extrapolation_leverage=float(q @ np.linalg.inv(design.T @ design) @ q),
    )


def check_predictions(history, data):
    for name, expected in data["inputs"].items():
        assert hashlib.sha256((history / name).read_bytes()).hexdigest() == expected
    with gzip.open(history / "GSE289836_barcode_mappings_true_annotated.csv.gz", "rt") as f:
        records = sorted(csv.DictReader(f), key=lambda r: int(r["barcode_number"]))
    features = [
        name.removeprefix("step2_")
        for name in records[0]
        if name.startswith("step2_") and "code" not in name
    ]
    acts = np.array([[int(row["step3_" + k]) for k in features] for row in records])
    pre = np.array([[int(row["step2_" + k]) for k in features] for row in records])
    codes, groups = np.unique(pre, axis=0, return_inverse=True)
    with np.load(history / "iris_condition_counts.npz") as files:
        counts, n = files["counts"].astype(float), files["n"]
    expr = np.log1p(1e4 * counts / np.maximum(1, counts.sum(axis=1, keepdims=True)))
    ismid = np.all(acts == -1, axis=1)
    mid = {groups[i]: i for i in np.flatnonzero(ismid & (n >= 10))}
    end = {g: np.flatnonzero((groups == g) & ~ismid & (n >= 10)) for g in mid}
    delta = 0.0
    for fold in data["folds"]:
        held = fold["held"]
        train = sorted(g for g in mid if len(end[g]) and g not in held)
        genes = np.argsort(-np.mean([expr[end[g]].mean(0) for g in train], axis=0), kind="stable")[:64]
        y = expr[:, genes]
        origins = np.stack([y[mid[g]] for g in train])
        mean = origins.mean(0)
        pca = np.linalg.svd(origins - mean, full_matrices=False)[2][:3]
        coords = {g: (y[index] - mean) @ pca.T for g, index in mid.items()}
        center = codes[train].mean(0)

        def features_for(g, i, j):
            a = acts[i] - acts[j]
            return (a, np.r_[a, np.kron(coords[g], a)], np.r_[a, np.kron(codes[g] - center, a)])

        train_rows, targets, weights = [], [], []
        for g in train:
            pairs = list(itertools.combinations(end[g], 2))
            for i, j in pairs:
                train_rows.append(features_for(g, i, j))
                targets.append(y[i] - y[j])
                weights.append(1 / len(pairs))
        weights = np.array(weights) / np.sum(weights)
        models = []
        for raw in zip(*train_rows):
            raw = np.array(raw)
            scale = np.sqrt(np.average(raw**2, axis=0, weights=weights))
            scale[scale < 1e-8] = 1.0
            x = raw / scale * np.sqrt(weights[:, None])
            x_aug = np.vstack((x, np.sqrt(0.1) * np.eye(x.shape[1])))
            y_aug = np.vstack((targets * np.sqrt(weights[:, None]), np.zeros((x.shape[1], 64))))
            coef = np.linalg.lstsq(x_aug, y_aug, rcond=None)[0]
            models.append(coef / scale[:, None])
        for row in data["rows"]:
            if sorted((row["prefix"], row["other"])) != held:
                continue
            i, j = row["contrast"]
            zero = np.linalg.norm(y[i] - y[j]) / np.sqrt(y.shape[1])
            delta = max(delta, abs(zero - row["rmse"]["zero"]))
            for name, x, b in zip(
                ("action", "real", "prefix"), features_for(row["prefix"], i, j), models
            ):
                rmse = float(np.sqrt(np.mean((x @ b - (y[i] - y[j])) ** 2)))
                delta = max(delta, abs(rmse - row["rmse"][name]))
    assert delta < 1e-9
    return delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--run", default=Path(__file__).resolve().parent, type=Path)
    args = parser.parse_args()
    run = args.run
    data = json.loads((run / "scores.json").read_text(encoding="utf8"))
    witness = json.loads((run / "witness.json").read_text(encoding="utf8"))
    check = dict(
        scores_checked=4 * len(data["rows"]),
        max_rmse_delta=check_predictions(args.history, data),
        witness_gaps=check_witness(witness),
        examples=exact_examples(),
    )
    (run / "verification.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf8")
    print(json.dumps(check, indent=2))
