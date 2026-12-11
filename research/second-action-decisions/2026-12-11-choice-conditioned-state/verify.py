"""Recompute the saved CHLA-9 decision updates and physical assay losses."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


TOL = 1e-12


def check(a, b, errors):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    errors.append(float(np.max(np.abs(a - b))))
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)


def primal(x, y):
    strength = max(np.square(x).sum() / len(x), TOL)
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * strength, x.T @ y)


def direct(x, q, y, config):
    name, kernel, multiplier = config
    if name == "common":
        return np.full(len(q), y.mean()), np.zeros(len(y))
    center, scale = x.mean(0), np.maximum(0.15, x.std(0))
    x, q = (x - center) / scale, (q - center) / scale
    queries = np.concatenate((x, q))
    if kernel == "linear":
        gram = np.array([[np.mean(a * b) for b in x] for a in queries])
    else:
        distances = np.array([[np.square(a - b).mean() for b in x] for a in queries])
        upper = distances[np.triu_indices(len(x), 1)]
        width = np.median(upper[upper > TOL]) if np.any(upper > TOL) else 1.0
        gram = np.exp(-distances / width)
    h = np.eye(len(y)) - np.ones((len(y), len(y))) / len(y)
    train = h @ gram[:len(y)] @ h
    test = (gram[len(y):] - gram[:len(y)].mean(0)) @ h
    strength = multiplier * max(train.trace() / len(y), TOL)
    dual = np.linalg.solve(train + np.eye(len(y)) * strength, y - y.mean())
    return y.mean() + test @ dual, dual


def regret(menu, score):
    cost = menu.mean()
    if score > TOL:
        cost = menu[0]
    elif score < -TOL:
        cost = menu[1]
    return cost - menu.min()


def winner(menu):
    best = np.flatnonzero(menu <= menu.min() + TOL)
    return int(best[0]) if len(best) == 1 else -1


def main(panel, root, output):
    summary = json.loads((root / "scores.json").read_text())
    digest = hashlib.sha256(panel.read_bytes()).hexdigest()
    assert digest == summary["source"]["archive_sha256"]
    with np.load(panel, allow_pickle=False) as p:
        native, rna = p["static_z"], p["rna"][:, p["observed"]].astype(float)
        index = {str(v): i for i, v in enumerate(p["samples"])}
        drugs = [np.flatnonzero(p["action_id"] == v).item() for v in ("PFI-4", "FX-11")]
        full = {int(p["lineage"][r]): p["replicates"][r] for r in np.flatnonzero(p["phase"] == 4)}
    report = dict(archive_sha256=digest, paths={})
    for name, path in summary["paths"].items():
        folder, stages = root / name, path["stages"]
        with np.load(folder / "policies.npz", allow_pickle=False) as saved:
            predictions = {k: saved[k] for k in path["scores"]}
            ids, held = saved["lineage"], saved["held"]
        np.testing.assert_array_equal(ids, [g for g in sorted(full) if all(f"{s}.{g}" in index for s in stages)])
        np.testing.assert_array_equal(held, list(combinations(range(len(ids)), 2)))
        raw = np.stack([full[g] for g in ids])
        menu = raw[:, drugs, :].mean(2)
        target = menu[:, 1] - menu[:, 0]
        winners = np.array([[winner(x[:, r]) for r in range(3)] for x in raw])
        stable = (winners == winners[:, :1]).all(1) & np.isin(winners[:, 0], drugs)
        opposite = np.array([stable[i] and stable[j] and winners[i, 0] != winners[j, 0] for i, j in held])
        assert opposite.sum() == path["support"]["full_menu_reversals"]
        errors, direct_errors, moments = [], [], []
        rows = np.array([[index[f"{s}.{g}"] for s in stages] for g in ids])
        for f, test in enumerate(held):
            train = np.setdiff1d(np.arange(len(ids)), test)
            training, query = rows[train], rows[test]
            assert not np.intersect1d(training, query).size
            with np.load(folder / f"fold_{f:02}.npz", allow_pickle=False) as w:
                np.testing.assert_array_equal(w["train_sample_rows"], training)
                np.testing.assert_array_equal(w["held_sample_rows"], query)
                mean = native[training].mean(0)
                x, q, y = native[training] - mean, native[query] - mean, target[train]
                check(mean, w["mean"], errors)
                check(y.mean(), w["common"], errors)
                maps = [np.eye(x.shape[2]) + primal(x[:, j], x[:, j + 1] - x[:, j]) for j in range(len(stages) - 1)]
                probe = primal(x[:, -1], y - y.mean())
                check(maps, w["transition"], errors)
                check(probe, w["direction"][-1], errors)
                scores = []
                for j in range(len(stages)):
                    z = q[:, j]
                    for step, matrix in enumerate(maps[j:], j + 1):
                        z = z @ matrix
                        if j == 0:
                            check(z, w["open_states"][:, step], errors)
                    score = y.mean() + z @ probe
                    scores.append(score)
                    check(score, y.mean() + q[:, j] @ w["direction"][j], errors)
                moments.append(np.stack(scores, axis=1))
                correction = sum((q[:, j + 1] - q[:, j] @ a) @ w["direction"][j + 1] for j, a in enumerate(maps))
                check(scores[0] + correction, scores[-1], errors)
                check(scores[0], predictions["open"][f], errors)
                check(scores[-1], predictions["observed_cut"][f], errors)
                origin = predictions["direct_origin"][f]
                check(origin + correction, predictions["origin_plus_innovation_vdc3"][f], errors)
                check(origin + correction[::-1], predictions["origin_plus_swapped_innovation_vdc3"][f], errors)
                configs = json.loads((folder / f"direct_{f:02}.json").read_text())
                fitted = {}
                for j, stage in enumerate([*stages, "cut_only"]):
                    visits = slice(-1, None) if stage == "cut_only" else slice(None, j + 1)
                    source = rna if configs[stage][0] == "rna" else native
                    calculated, fitted[stage] = direct(source[training][:, visits], source[query][:, visits], y, configs[stage])
                    key = "direct_cut_only" if stage == "cut_only" else ("direct_origin" if j == 0 else "direct_through_" + stage)
                    check(calculated, predictions[key][f], direct_errors)
                np.savez_compressed(folder / f"verified_direct_weights_{f:02}.npz", **fitted, response_mean=y.mean())
        verified = 0
        baseline = predictions["common"]
        for method, value in predictions.items():
            cost = np.array([[regret(menu[i], value[f, j]) for j, i in enumerate(row)] for f, row in enumerate(held)])
            common = np.array([[regret(menu[i], baseline[f, j]) for j, i in enumerate(row)] for f, row in enumerate(held)])
            gain = common - cost
            measures = path["scores"][method]
            check(cost.mean(), measures["regret"], errors)
            check(gain.clip(0).mean(), measures["regret_recovered_vs_common"], errors)
            check((-gain).clip(0).mean(), measures["regret_added_vs_common"], errors)
            check(np.sqrt(np.square(value - target[held]).mean()), measures["margin_rmse"], errors)
            for i, line in enumerate(ids):
                check(cost[held == i].mean(), measures["regret_by_lineage"][str(line)], errors)
            valid = ((value > TOL) & (target[held] > TOL)) | ((value < -TOL) & (target[held] < -TOL))
            assert (valid.all(1) & opposite).sum() == measures["strict_full_supported"]
            verified += value.size
        values = np.stack(moments)
        gap = values[:, 0] - values[:, 1]
        last = gap[:, -1]
        by_stage = {}
        for j, stage in enumerate(stages):
            norm = np.linalg.norm(gap[:, j]) * np.linalg.norm(last)
            by_stage[stage] = dict(
                value_gap_rms_relative_to_observed_cut=float(np.linalg.norm(gap[:, j]) / np.linalg.norm(last)) if np.any(last) else None,
                value_gap_cosine_to_observed_cut=float(gap[:, j] @ last / norm) if norm else None)
        report["paths"][name] = dict(policy_rows_verified=verified, state_and_scoring_checks=len(errors),
                                     maximum_error=max(errors), direct_replay_checks=len(direct_errors),
                                     maximum_direct_prediction_error=max(direct_errors), by_stage=by_stage)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.panel, args.run, args.out)
