"""Check saved EKAR states, timing embargo, and scores from independent readout."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from clock_branch import groups, panels, read_dose


def cdf_rows(x):
    basis = np.triu(np.ones((4, 4)))[:, :3]
    return x @ basis


def errors(pred, observed):
    diff = cdf_rows(pred - observed)
    return [np.mean(diff**2, axis=(0, 2)), np.mean((diff[1]-diff[0])**2, axis=1)]


def main(args):
    directory = args.run
    report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    originals = [read_dose(args.panels / f"dose{i}.npz") for i in (1, 10)]
    max_replay = max_compose = max_score = 0.
    history, matrices = {}, {}
    with np.load(directory / "distributions.npz", allow_pickle=False) as arr:
        for hold, summary in report["held"].items():
            poison = []
            for x, plate, well, arm in originals:
                fake = x.copy()
                fake[plate == hold, :] += 1
                fake[plate != hold, 6:] += 100
                poison.append((fake, plate, well, arm))
            original, _, matched = panels(originals, hold)
            corrupt, _, corrupted_matched = panels(poison, hold)
            train, test = groups(original, hold)
            corrupted_train, _ = groups(corrupt, hold)
            assert len(matched) == len(corrupted_matched)
            for left, right in zip(matched, corrupted_matched):
                assert left[:2] == right[:2]
                np.testing.assert_array_equal(left[2], right[2])
            assert len(train) == len(corrupted_train)
            for lrow, rrow in zip(train, corrupted_train):
                assert lrow[:3] == rrow[:3]
                np.testing.assert_array_equal(lrow[3:], rrow[3:])
            assert all(day == hold for _, day, *_ in test)
            actuals, scores = {}, {}
            with np.load(directory / f"operators_{hold}.npz", allow_pickle=False) as operators:
                for d, _, g, p, p_full, q, q_full in test:
                    key = f"{hold}_{d}_{g}"
                    observed = arr[f"{key}_observed"]
                    np.testing.assert_array_equal(observed, np.array([p, q, p_full, q_full]))
                    factual = observed[:2, 3:]
                    actuals[d, g] = cdf_rows(factual[1] - factual[0])
                    for name in summary["scores_by_half_hour"]:
                        prediction = arr[f"{key}_{name}"]
                        scores.setdefault(name, []).append(
                            errors(prediction, factual) + errors(prediction, observed[2:, 3:]))
                    for name in ("snapshot", "branch", "dense"):
                        q_model = operators[name][d]
                        np.testing.assert_allclose(q_model.sum(axis=-1), 0., atol=1e-12, rtol=0)
                        assert (q_model[:, ~np.eye(4, dtype=bool)] >= 0).all()
                        after = []
                        for a in (0, 1):
                            gen = q_model[a]
                            mid = ((p[0] + q[0])/2) @ expm(q_model[0])
                            after.append([mid @ expm(h*gen) for h in np.arange(.5, 4.1, .5)])
                            composed = expm(1.5*gen) @ expm(2.5*gen)
                            max_compose = max(max_compose, float(abs(composed - expm(4*gen)).max()))
                        max_replay = max(max_replay, float(abs(np.array(after)-arr[f"{key}_{name}"]).max()))
                    start = (p[0]+q[0])/2
                    mid = (p[2]+q[2])/2
                    path = np.array([[mid @ expm(h*gen) for h in np.arange(.5, 4.1, .5)]
                                     for gen in operators["branch"][d]])
                    max_replay = max(max_replay, float(abs(path-arr[f"{key}_updated"]).max()))
                    assert np.isclose(start.sum(), 1.)
                for name, val in scores.items():
                    recalculated = np.sqrt(np.mean(val, axis=0))
                    max_score = max(max_score, float(abs(recalculated -
                        np.asarray(summary["scores_by_half_hour"][name])).max()))
                history[hold] = {f"dose_{(1, 10)[d]}": np.sqrt(np.mean(
                    (actuals[d, 1] - actuals[d, 0])**2, axis=1))[[1, 3, 7]].tolist() for d in (0, 1)}
                matrices[hold] = {"matched_short_steps": len(matched), "snapshot_train_groups": len(train),
                                  "held_groups": len(test)}
    assert max(max_replay, max_compose, max_score) < 1e-10
    print(json.dumps(dict(poisoned_late_train_and_all_held_values_leave_fit_inputs_unchanged=True,
                          stored_prediction_max_abs_error=max_replay, compose_max_abs_error=max_compose,
                          saved_score_max_abs_error=max_score, fold_sizes=matrices,
                          measured_history_double_contrast_cdf_rms_at_1_2_4h=history), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    main(parser.parse_args())
