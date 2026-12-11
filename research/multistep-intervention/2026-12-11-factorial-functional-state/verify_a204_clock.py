"""Verify saved A204 forecasts and quantify the observed structural violations."""

import json
from pathlib import Path
import sys

import numpy as np


WEIGHTS = np.array([1., -1., -1., 1.])


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(folder, prior):
    scores, forecasts = [load(folder / (name + ".json")) for name in ("scores", "predictions")]
    open_scores = {(r["fold"], r["budget"], r["model"]): r for r in scores["open"]}
    updates = {(r["fold"], r["budget"], r["model"]): r for r in scores["updated"]}
    absolute_error = 0.
    for fold in forecasts:
        truth = np.asarray(fold["truth"])
        late_truth = truth[:, 2:] - truth[:, 1:2]
        for budget in ("known_reference", "blind_reference"):
            for label, fitted in fold["open"][budget].items():
                fitted = np.asarray(fitted)
                aggregate = open_scores[fold["fold"], budget, label]
                estimates = (("origin", truth[:, 2:], fitted[:, 2:]),
                             ("after_day7", late_truth, fitted[:, 2:] - fitted[:, 1:2]))
                for key, actual, expected in estimates:
                    observed_err = WEIGHTS @ (expected - actual)
                    absolute_error = max(absolute_error, float(np.max(abs(
                        observed_err ** 2 - aggregate[key]["double_mse"]
                    ))))
                if label == "exponential" and budget == "known_reference" and not scores["hold_reciprocal"]:
                    known = prior[fold["fold"]]
                    np.testing.assert_allclose(fitted[:, 2:], known, rtol=1e-12, atol=1e-12)
            continued = np.array(fold["open"][budget]["exponential"])
            updated_output = np.array(fold["updated"][budget]["readout_only"])
            np.testing.assert_allclose(continued[:, 2:] - continued[:, 1:2],
                                       updated_output - truth[:, 1:2], atol=1e-12, rtol=0.)
            for label, values in fold["updated"][budget].items():
                expected = np.asarray(values) - truth[:, 1:2]
                record = updates[fold["fold"], budget, label]["after_day7"]
                np.testing.assert_allclose(np.mean((expected - late_truth)**2, axis=0),
                                           record["arm_mse"], atol=1e-12, rtol=0.)
    assert absolute_error < 1e-12 and scores["replay_error"] < 1e-12
    return scores, absolute_error


def reverse(name):
    a, b = name.split("__")
    return b + "__" + a


def structure(scores):
    truth = {name: np.asarray(row) for name, row in scores["true_double"].items()}
    ratios = {}
    pair_errors = []
    rays = np.array([[1., 1.], [1., 14 / 11]])
    clock_errors = []
    for name, row in truth.items():
        a, b = row[2:]
        valid = np.sign(a) == np.sign(b) and abs(a) <= abs(b) <= 14 / 11 * abs(a)
        ratios[name] = {"early_and_late_double": [a, b],
                        "same_sign_monotone_concave": bool(valid)}
        diffs = (rays @ np.array([a, b]) / (rays ** 2).sum(1))[:, None] * rays - row[None, 2:]
        clock_errors.append(0. if valid else float(np.min(np.mean(diffs ** 2, axis=1))))
        if name < reverse(name):
            pair_errors.append(((row[2:] - truth[reverse(name)][2:]) / 2) ** 2)
    return {"actual_late_clock_bounds": ratios,
            "minimum_per_rectangle_clock_rmse": float(np.sqrt(np.mean(clock_errors))),
            "minimum_reciprocity_rmse_by_horizon": np.sqrt(np.mean(pair_errors, axis=0)).tolist()}


if __name__ == "__main__":
    prior = {fold: record["forecasts"]["flow_facts"] for fold, record in load(Path(sys.argv[3])).items()}
    primary, primary_error = verify(Path(sys.argv[1]), prior)
    reciprocal, reciprocal_error = verify(Path(sys.argv[2]), prior)
    for scores in (primary, reciprocal):
        paired = {(r["fold"], r["budget"], r["model"]): r for r in scores["open"]}
        for row in scores["open"]:
            model, fold, budget = row["model"], row["fold"], row["budget"]
            if model == "symmetric":
                continue
            other_budget = "blind_reference" if budget == "known_reference" else "known_reference"
            np.testing.assert_allclose(row["origin"]["double"],
                                       paired[fold, other_budget, model]["origin"]["double"],
                                       rtol=0., atol=1e-12)
            if scores["hold_reciprocal"] and model in ("exponential", "rational", "linear", "capped"):
                np.testing.assert_allclose(row["origin"]["double"],
                                           paired[reverse(fold), budget, model]["origin"]["double"],
                                           rtol=0., atol=1e-12)
    result = structure(primary)
    result["recomputed_max_double_mse_error"] = max(primary_error, reciprocal_error)
    result["saved_state_replay_max"] = max(primary["replay_error"], reciprocal["replay_error"])
    Path(sys.argv[4]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
