"""Score finite matched assignments that isolate the value of a comparative advantage."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from submenu import OPTIONS, TOL


def signs(x):
    return (x > TOL).astype(int) - (x < -TOL).astype(int)


def schedule_rows(archive, stage, line):
    accesses = defaultdict(dict)
    rows = archive["test"]
    for i, (pair, f, r) in enumerate(zip(archive["pair"], archive["combo_fold"], rows)):
        slot = accesses[int(pair)].setdefault((str(stage[r]), int(f)), [])
        slot.append(i)
    cases = []
    for entries in accesses.values():
        count = len({a for a, _ in entries})
        for stage_fold, e in entries.items():
            stage_count = sum(s == stage_fold[0] for s, _ in entries)
            assert len(e) == 2 and line[rows[e[0]]] != line[rows[e[1]]]
            e.sort(key=lambda n: str(line[rows[n]]))
            cases.append((*e, 1. / (len(accesses) * count * stage_count)))
    return cases


def main():
    p = argparse.ArgumentParser()
    p.add_argument("panel", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with np.load(args.panel, allow_pickle=False) as raw:
        reps, line, stage = (raw[key] for key in ("rep", "ids", "stage"))
    with np.load(args.archive, allow_pickle=False) as a:
        cases = schedule_rows(a, stage, line)
        row = a["test"]
        forecasts = np.stack([a[k] for k in OPTIONS])
    y = reps.mean(2)
    lo, hi = reps.min(2), reps.max(2)
    choice_weights = {key: np.zeros_like(y) for key in OPTIONS}
    regret = {key: 0. for key in OPTIONS}
    correct = {key: 0. for key in OPTIONS}
    quality = {"supported_count": 0, "supported_weight": 0., "oracle_abs_difference": 0.}
    archive_cells, archive_signs, archive_weights = [], [], []
    diff_verify = []
    assert abs(sum(w for _, _, w in cases) - 1) < 1e-12
    for i, j, case_weight in cases:
        mask = np.isfinite(forecasts[0, i])
        assert np.array_equal(mask, np.isfinite(forecasts[0, j])) and mask.sum() == 12
        candidates = np.array(list(combinations(np.flatnonzero(mask), 2)))
        aa, bb = candidates.T
        per = case_weight / len(candidates)
        r, t = row[i], row[j]
        D = y[r, aa] + y[t, bb] - y[r, bb] - y[t, aa]
        L = lo[r, aa] + lo[t, bb] - hi[r, bb] - hi[t, aa]
        U = hi[r, aa] + hi[t, bb] - lo[r, bb] - lo[t, aa]
        strict = (L > TOL).astype(int) - (U < -TOL).astype(int)
        quality["supported_count"] += int(np.count_nonzero(strict))
        quality["supported_weight"] += per * np.count_nonzero(strict)
        quality["oracle_abs_difference"] += per * np.sum(abs(D))
        all_signs = []
        for k, name in enumerate(OPTIONS):
            s = signs(forecasts[k, i, aa] + forecasts[k, j, bb] - forecasts[k, i, bb] - forecasts[k, j, aa])
            all_signs.append(s)
            p1 = (1 + s) / 2.
            first = y[r, aa] + y[t, bb]
            second = y[r, bb] + y[t, aa]
            brute = (np.maximum(first, second) - (p1 * first + (1 - p1) * second)) / 2
            evaluated = (abs(D) - s * D) / 4
            diff_verify.append(np.max(abs(brute - evaluated)))
            regret[name] += per * np.sum(evaluated)
            correct[name] += per * np.count_nonzero((strict != 0) & (s == strict))
            weight = choice_weights[name]
            alpha = per * s / 4
            np.add.at(weight[r], aa, alpha)
            np.add.at(weight[t], bb, alpha)
            np.add.at(weight[r], bb, -alpha)
            np.add.at(weight[t], aa, -alpha)
        archive_cells.append(np.column_stack([np.full(len(aa), r), np.full(len(aa), t), aa, bb]))
        archive_signs.append(np.stack(all_signs, axis=1))
        archive_weights.append(np.full(len(aa), per))
    ref = choice_weights["direct_full"]
    methods = {}
    for name in OPTIONS:
        delta = choice_weights[name] - ref
        gain = float((delta * y).sum())
        a, b = delta * lo, delta * hi
        diff_verify.append(abs(gain - (regret["direct_full"] - regret[name])))
        methods[name] = {"regret": float(regret[name]), "gain": gain,
                         "technical_gain_bounds": [float(np.minimum(a, b).sum()), float(np.maximum(a, b).sum())],
                         "correct_given_supported": float(correct[name] / quality["supported_weight"])}
    assert max(diff_verify) < 5e-13
    score = {"matched_stage_fold_instances": len(cases), "pair_assignments": 66 * len(cases),
             "quality": quality, "methods": methods, "max_assignment_replay_error": float(max(diff_verify))}
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "assignments.npz", cells=np.concatenate(archive_cells),
                        signs=np.concatenate(archive_signs), weights=np.concatenate(archive_weights),
                        coefficient=np.stack(list(choice_weights.values())), methods=OPTIONS)
    (args.out / "scores.json").write_text(json.dumps(score, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
