"""Evaluate fixed-capacity history partitions on two measured suffixes in held-out donors."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from sum_flow import cdf, cutpoints, load_panel


METHODS = ("cross_both", "cross_rest", "mean_both", "cross_branch")
PAIRS = np.array(list(combinations(range(6), 2)), dtype=int)
METRICS = ("endpoint", "branch", "centered_branch", "double", "history_rest", "history_stim")


def partitions():
    # Canonical order: new labels first appear as 0, 1, 2, ... .
    rows = [(0,)]
    for _ in range(5):
        rows = [(*r, g) for r in rows for g in range(max(r) + 2)]
    return np.asarray(rows)


def distances(train):
    """Two donors, six histories, two suffixes, fifteen CDF coordinates."""
    delta = train[:, :, None] - train[:, None, :]
    u, v = delta
    bu, bv = u[:, :, 1] - u[:, :, 0], v[:, :, 1] - v[:, :, 0]
    return np.stack([(u * v).mean(axis=(2, 3)), (u[:, :, 0] * v[:, :, 0]).mean(2),
                     np.square((u + v) / 2).mean(axis=(2, 3)), (bu * bv).mean(2)])


def partition_weights(states):
    # Every pair in a class contributes 1 / class_size to its dispersion.
    i, j = PAIRS.T
    sizes = (states[:, :, None] == states[:, None, :]).sum(2)
    return (states[:, i] == states[:, j]) / sizes[:, i]


def prototypes(train, states):
    mean = train.mean(0)
    books = np.full((len(states), 6, *mean.shape[1:]), np.nan)
    for p, s in enumerate(states):
        for c in range(s.max() + 1):
            books[p, c] = mean[s == c].mean(0)
    return books


def risks(pred, truth):
    error = pred - truth
    delta = error[:, :, 1] - error[:, :, 0]
    centered = delta - delta.mean(1, keepdims=True)
    i, j = PAIRS.T
    by_history = error[:, i] - error[:, j]
    double = delta[:, i] - delta[:, j]
    estimates = [error, delta, centered, double, by_history[:, :, 0], by_history[:, :, 1]]
    return np.stack([np.square(v).reshape(len(pred), -1).mean(1) for v in estimates], axis=-1)


def summarize(values, donors):
    # values are already within-donor mean squared errors, including random partitions.
    per = np.sqrt(values)
    return dict(rmse=dict(zip(METRICS, np.sqrt(values.mean(0)).tolist())),
                donor_rmse={str(d):dict(zip(METRICS, row.tolist())) for d,row in zip(donors,per)})


def run(panel, out):
    donors, histories, cells = load_panel(panel)
    if len(donors) != 3 or len(histories) != 6:
        raise ValueError("Expected three donors and six histories")
    out.mkdir(parents=True, exist_ok=True)
    states = partitions()
    size = states.max(1) + 1
    np.testing.assert_array_equal(np.bincount(size)[1:], [1, 31, 90, 65, 15, 1])
    w = partition_weights(states)
    i, j = PAIRS.T
    measures = {}
    choices = {}
    for d, donor in enumerate(donors):
        train_ids = np.flatnonzero(np.arange(3) != d)
        cuts = cutpoints(cells, train_ids, range(6))

        def observe(idx):
            return np.array([[cdf(cells[idx,h,a][1], cuts) for a in (0,1)] for h in range(6)])

        train = np.stack([observe(t) for t in train_ids])
        distance = distances(train)
        obj = distance[:, i, j] @ w.T
        selected = np.empty((len(METHODS),6), dtype=int)
        for k in range(1, 7):
            options = np.flatnonzero(size == k)
            selected[:, k-1] = options[np.argmin(obj[:, options], axis=1)]
        book = prototypes(train, states)
        pred = book[np.arange(len(book))[:, None], states]
        zero_suffix = np.repeat(train.mean(axis=(0,2))[:, None, :], 2, axis=1)
        # Both branches are read from one saved history state. Held-out observations
        # are formed only after all partition choices and predictions are fixed.
        truth = observe(d)
        per_model = risks(pred, truth)
        checks = risks(zero_suffix[None], truth)[0]
        shared = np.flatnonzero(size == 1).item()
        full = np.flatnonzero(size == 6).item()
        np.testing.assert_allclose(pred[full], train.mean(0), rtol=0, atol=0)
        np.testing.assert_array_equal(pred[shared], np.repeat(pred[shared,:1], 6, axis=0))
        np.testing.assert_array_equal(zero_suffix[:,1]-zero_suffix[:,0], np.zeros_like(zero_suffix[:,0]))
        np.testing.assert_allclose(checks[2:4], per_model[shared,2:4], rtol=0, atol=1e-14)
        key = str(donor)
        choices[key] = {}
        for k in range(1,7):
            for method, p in zip(METHODS, selected[:,k-1]):
                measures.setdefault((k,method), []).append(per_model[p])
                labels = states[p]
                choices[key].setdefault(str(k), {})[method] = [
                    histories[labels == c].tolist() for c in range(k)]
            measures.setdefault((k,"uniform_partition"), []).append(per_model[size==k].mean(0))
        measures.setdefault((0,"zero_suffix"), []).append(checks)
        np.savez_compressed(out / f"fold_{d}.npz", donors=donors, histories=histories,
                            held_donor=d, train_donor=train_ids, cuts=cuts, pairs=PAIRS, methods=METHODS,
                            metrics=METRICS, train_cdf=train, truth=truth, distance=distance, objective=obj,
                            partitions=states, size=size, selected=selected, prototype=book, pred=pred,
                            mse=per_model, zero_suffix=zero_suffix, zero_suffix_mse=checks)
    result = {"primary_k":3, "units":donors.tolist(), "histories":histories.tolist(),
              "dimension":15, "partition_count":np.bincount(size)[1:].tolist(),
              "zero_suffix":summarize(np.stack(measures[0,"zero_suffix"]), donors),
              "by_k":{str(k):{m:summarize(np.stack(measures[k,m]), donors)
                              for m in (*METHODS,"uniform_partition")} for k in range(1,7)},
              "chosen_partitions":choices,
              "scope":"Seen schedules. No held-out donor samples consumed before prediction. "
                      "Five author-pooled marker ranks. Random reference averages partition MSE."}
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.panel, args.out)
