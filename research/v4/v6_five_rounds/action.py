"""Retrospective reference-centered comparisons on the frozen sci-Plex wells."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ALPHAS = (0.01, 0.1, 1.0, 10.0)
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_features(reference, action, train, mode, permutation=None):
    center, scale = reference[train].mean(0), reference[train].std(0).clip(min=0.1)
    normalized = (reference - center) / scale
    _, _, axes = np.linalg.svd(normalized[train], full_matrices=False)
    state = normalized @ axes[:8].T
    state /= state[train].std(0).clip(min=0.1)
    state = np.tanh(state)
    if permutation is not None:
        state = state[permutation]
    if mode == "additive":
        return action
    if mode == "shared_gain":
        # One common change in response amplitude, preserving the action coordinates.
        return action * (1.0 + 0.25 * state[:, :1])
    return np.column_stack((action, (action[:, :, None] * state[:, None, :] / np.sqrt(8)).reshape(len(state), -1)))


def predict(features, shift_train, train, queries, alpha, query_features=None):
    known = features[train]
    dual = np.linalg.solve(known @ known.T + alpha * np.eye(len(train)), shift_train)
    query = features[queries] if query_features is None else query_features
    return query @ known.T @ dual


def error(delta, target):
    return np.sqrt(np.mean((delta - target)**2, axis=1))


def scores_from(data):
    labels = data["well_labels"]
    reference = data["reference"]
    shift = data["observed"] - reference
    lines, replicate = labels[:, 0], labels[:, 1]
    conditions = np.array(["|".join(row) for row in labels[:, 4:6]])
    _, code = np.unique(conditions, return_inverse=True)
    action = np.eye(code.max() + 1)[code]
    all_scores, audits = {}, {}
    for held in sorted(set(lines)):
        train = np.flatnonzero((lines != held) & (replicate == "rep1"))
        validation = np.flatnonzero((lines != held) & (replicate == "rep2"))
        test = np.flatnonzero(lines == held)
        assert len(train) == len(validation) == len(test) == 88
        assert set(conditions[train]) == set(conditions[test])
        rows = {"persistence": error(np.zeros_like(shift[test]), shift[test])}
        permute = np.arange(len(shift))
        for part in (train, validation, test):
            for line in sorted(set(lines[part])):
                ids = part[lines[part] == line]
                permute[ids] = np.roll(ids, 1)
        audits[held] = {}
        for name in ("additive", "shared_gain", "free_interaction", "permuted_interaction"):
            features = make_features(reference, action, train, name,
                                     permute if name == "permuted_interaction" else None)
            zero = make_features(reference, np.zeros_like(action), train, name)
            candidates = [(float(error(predict(features, shift[train], train, validation, alpha) * strength,
                                             shift[validation]).mean()), alpha, strength)
                          for alpha in ALPHAS for strength in STRENGTHS]
            validation_rmse, alpha, strength = min(candidates)
            fit = predict(features, shift[train], train, test, alpha)
            reference_prediction = predict(features, shift[train], train, test, alpha, zero[test])
            np.testing.assert_array_equal(reference_prediction, np.zeros_like(fit))
            rows[name] = error(fit, shift[test])
            rows[name + "_calibrated"] = error(strength * fit, shift[test])
            audits[held][name] = dict(alpha=alpha, validated_strength=strength,
                                      calibrated_validation_rmse=validation_rmse, zero_reference_exact=True)
        all_scores[held] = {arm: dict(rmse=float(loss.mean()), well_rmse=loss.tolist()) for arm, loss in rows.items()}
    macro = {arm: float(np.mean([case[arm]["rmse"] for case in all_scores.values()]))
             for arm in next(iter(all_scores.values()))}
    return dict(summary=macro, line_scores=all_scores, audits=audits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        results = scores_from(data)
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = dict(input_sha256=digest(args.data), script_sha256=digest(Path(__file__)), numpy=np.__version__,
                   wells=264, **results)
    (args.out / "result.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(results["summary"]))


if __name__ == "__main__":
    main()
