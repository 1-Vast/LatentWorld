"""Independent sparse-matrix replay and held-repeat attribution of local event scores."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


def operator(law):
    n_age = law.shape[1]
    n = 2 * n_age + 2
    mat = np.zeros((n, n))
    for p in range(2):
        for age in range(n_age):
            index = p * n_age + age
            q, m = law[p, age]
            mat[index, p * n_age + min(age + 1, n_age - 1)] += 1 - q
            mat[index, n - 1] += q * m
            mat[index, n_age if p == 0 else n - 2] += q * (1 - m)
    mat[-2:, -2:] = np.eye(2)
    assert np.max(np.abs(mat.sum(axis=1) - 1)) < 1e-12
    return csr_matrix(mat.T)


def raw_labels(data, hours):
    return np.array([[row["event"] if row["duration"] <= duration else 0 for duration in hours] for row in data])


def independent_weights(data):
    action = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(data):
        action[row["action"]][(row["workbook"], row["family"])].append(i)
    w = np.zeros(len(data))
    for groups in action.values():
        for rows in groups.values():
            w[rows] = 1 / (len(action) * len(groups) * len(rows))
    return w


def brier(data, pred, hours):
    w = independent_weights(data)
    truth = np.eye(3)[raw_labels(data, hours)]
    return np.sum(((pred - truth) ** 2).sum(axis=2) * w[:, None], axis=0)


def event_scores(data, laws, actions):
    # Local per-frame score on all known-birth tracks, including right-censored
    # exposure up to film end. The mark score only uses actual exits.
    score = {}
    for label in ("pooled", "clock", "destination", "joint", "memoryless"):
        k = laws[f"{label}_kernel"]
        timing, destination = [], []
        for row in data:
            action = actions.index(row["action"])
            birth = int(row["birth"] >= 72)
            n = row["duration"]
            t = row["transition"]
            phase = np.zeros(n, dtype=int)
            age = np.arange(n)
            exit_at = np.zeros(n, dtype=bool)
            if t >= 0:
                phase[t:] = 1
                age[t:] -= t
                exit_at[t - 1] = True
            if row["event"]:
                exit_at[-1] = True
            ages = np.minimum(age, k.shape[-2] - 1)
            q, m = k[action, birth, phase, ages].T
            timing.extend(-np.log(np.where(exit_at, q, 1 - q)))
            if t >= 0:
                destination.append(-np.log1p(-m[t - 1]))
            if row["event"]:
                destination.append(-np.log(m[-1] if row["event"] == 2 else 1 - m[-1]))
        score[label] = {"time_nll": float(np.mean(timing)), "destination_nll": float(np.mean(destination)),
                        "at_risk_steps": len(timing), "marked_exits": len(destination)}
    return score


def replay(batch, data, f, actions, fold, hours):
    test = f["test"]
    in_mask = (data["batch"] == batch) & (data["movie_end"] - data["birth"] >= 80) & (data["duration"] > 16)
    assert np.array_equal(test, data[in_mask])
    survivors = f["survivor_mask"]
    assert np.array_equal(survivors, test["duration"] > 32)
    max_error = 0.
    check_count = 0
    swap_all = np.empty_like(f["survivor_joint"])
    initial = f["joint_live"].reshape(len(test), -1)
    initial /= initial.sum(axis=1, keepdims=True)
    for label in ("pooled", "clock", "destination", "joint", "memoryless"):
        out = np.empty_like(f["open_" + label])
        state_out = np.empty_like(f[label + "_live"])
        settled_out = np.empty_like(f[label + "_settled"])
        law = f[label + "_kernel"]
        n_age = law.shape[3]
        for a in actions:
            for birth in (0, 1):
                individuals = (test["action"] == a) & ((test["birth"] >= 72) == birth)
                if not individuals.any():
                    continue
                state = np.zeros((2 * n_age + 2, individuals.sum()))
                transition = test["transition"][individuals]
                s = (transition >= 0) & (transition <= 16)
                age = np.where(s, 16 - transition, 16)
                state[s * n_age + age, np.arange(individuals.sum())] = 1
                op = operator(law[actions.index(a), birth])
                for h in range(1, max(hours) - 16 + 1):
                    state = op @ state
                    if h == 16:
                        state_out[individuals] = state[:-2].T.reshape(-1, 2, n_age)
                        settled_out[individuals] = state[-2:].T
                    if h + 16 in hours:
                        j = hours.index(h + 16)
                        out[individuals, j] = np.vstack([state[:-2].sum(axis=0), state[-2:]]).T
                if label == "joint":
                    ids = np.flatnonzero(individuals)
                    swapped = np.roll(ids, len(ids) // 2)
                    state = np.vstack([initial[swapped].T, np.zeros((2, len(ids)))])
                    for h in range(1, max(hours) - 32 + 1):
                        state = op @ state
                        if h + 32 in hours:
                            j = hours.index(h + 32)
                            target = np.flatnonzero(individuals[survivors])
                            columns = survivors[ids]
                            swap_all[target, j] = np.vstack([state[:-2, columns].sum(axis=0),
                                                             state[-2:, columns]]).T
        for computed, archive in ((out, f["open_" + label]), (state_out, f[label + "_live"]),
                                  (settled_out, f[label + "_settled"])):
            max_error = max(max_error, float(np.max(np.abs(computed - archive))))
            check_count += computed.size
    by_cause = {}
    for mode, group in (("open", test), ("survivor", test[survivors])):
        weights = independent_weights(group)
        truth = np.eye(3)[raw_labels(group, hours)]
        by_cause[mode] = {}
        for label, metrics in fold[mode].items():
            pred = f[f"{mode}_{label}"]
            max_error = max(max_error, float(np.max(np.abs(brier(group, pred, hours) - metrics["brier"]))))
            check_count += len(hours)
            by_cause[mode][label] = np.einsum("n,nhc->hc", weights, (pred - truth) ** 2).tolist()
    assert max_error < 2e-12
    return {"compared_values": check_count, "max_absolute_error": max_error, "by_cause": by_cause,
            "survivor_cross_phase_swap": brier(test[survivors], swap_all, hours).tolist(),
            "held_local_likelihood": event_scores(data[data["batch"] == batch], f, actions)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    with np.load(args.data) as f:
        data = f["cells"]
    report = json.loads((args.run / "scores.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(args.data.read_bytes()).hexdigest() == report["panel_sha256"]
    hours = [32 + round(h * 2) for h in report["horizons_after_cut"]]
    result = {}
    for batch, fold in report["folds"].items():
        with np.load(args.run / f"{batch}.npz", allow_pickle=False) as pred:
            result[batch] = replay(batch, data, pred, report["actions"], fold, hours)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
