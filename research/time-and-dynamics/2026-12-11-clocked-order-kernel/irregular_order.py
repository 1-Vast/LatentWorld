"""Leave a complete acquisition day and both physical three-pulse orders out."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from order import fit, predictions, read


# Pulse count, minimum interval, all disjoint reversed pairs, both words unseen,
# distinct unseen gap multisets, unseen pairs with the same interval before pulse 1.
EXPECTED = {
    "min10_optmean_rep1": ("2020-01-31", 85, 11, 27, 3, 2, 0),
    "min10_optmean_rep2": ("2021-04-06", 78, 11, 10, 8, 3, 1),
    "min20_optmean_rep1": ("2019-11-14", 48, 21, 1, 1, 1, 0),
    "min20_optmean_rep2": ("2019-11-09", 48, 21, 4, 4, 3, 0),
}
BEFORE, AFTER = 11, 9


def word(p):
    return tuple(map(int, np.diff(p)))


def select_pairs(pulses, held):
    t = pulses[held]
    training = {name: Counter(word(p[i:i+3]) for i in range(len(p)-2))
                for name, p in pulses.items() if name != held}
    all_pairs, selected = 0, []
    for i, j in combinations(range(len(t)-2), 2):
        a, b = word(t[i:i+3]), word(t[j:j+3])
        if a[0] == a[1] or a != b[::-1] or t[i+2]+AFTER >= t[j]-BEFORE:
            continue
        all_pairs += 1
        if any(c[a] or c[b] for c in training.values()):
            continue
        # Every measured and predicted contrast is short-then-long minus long-then-short.
        selected.append((i, j) if a[0] < a[1] else (j, i))
    prior_equal = sum(i > 0 and j > 0 and t[i]-t[i-1] == t[j]-t[j-1] for i, j in selected)
    support = (len(t), int(np.diff(t).min()), all_pairs, len(selected),
               len({word(t[i:i+3]) for i, _ in selected}), int(prior_equal))
    if support != EXPECTED[held][1:]:
        raise ValueError(f"Registered support changed for {held}: {support}")
    return selected, training


def selected_ids(path, field):
    # read() selects on the twelve observed minutes before the field's first pulse.
    with np.load(path, allow_pickle=False) as raw:
        first = int(np.flatnonzero(raw["light"])[0])
        window = raw["y"][:, max(0, first-12):first]
        keep = np.isfinite(window).sum(1) >= min(5, window.shape[1])
        ids = raw["track"][keep]
    if len(ids) != len(field.y):
        raise ValueError("Published track IDs must match the retained reporter rows")
    return ids


def evaluate(field, ids, pulses, pairs, train_counts, params):
    t = pulses[field.name]
    signal, _ = predictions(field, params, -1)
    # The erased version at cut -1 equals rank2. The zero contrast is an explicit baseline.
    signal = {m: signal[m] for m in params}
    signal["zero"] = np.zeros(len(field.times))
    archive = dict(time=field.times, light=field.light, retained_track_ids=ids,
                   **{"weight_"+m: p for m, p in params.items()})
    rows = []
    for n, (i, j) in enumerate(pairs):
        event = np.stack((t[i:i+3], t[j:j+3]))
        first, final = event[:, 0], event[:, -1]
        offsets = np.arange(-BEFORE, final[0]-first[0]+AFTER+1)
        clock = first[:, None]+offsets
        ix = np.searchsorted(field.times, clock)
        np.testing.assert_array_equal(field.times[ix], clock)
        for arm, v in enumerate(event):
            measured = field.times[ix[arm]][field.light[ix[arm]]]
            np.testing.assert_array_equal(measured[(measured >= v[0])], v)
        ok = np.isfinite(field.y[:, ix]).all(axis=(1, 2))
        if not ok.any():
            raise ValueError(f"No complete common tracks in {field.name} pair {n}")
        actual = field.y[ok][:, ix]
        base = len(offsets)-AFTER-2  # one minute before the final probe
        np.testing.assert_array_equal(clock[:, base], final-1)
        response = actual[:, :, -AFTER:]-actual[:, :, base, None]
        truth = (response[:, 0]-response[:, 1]).mean(0)
        first_base = BEFORE-1
        prefix = actual[:, :, BEFORE+1:BEFORE+AFTER+1]-actual[:, :, first_base, None]
        placebo = (prefix[:, 0]-prefix[:, 1]).mean(0)
        key = f"pair_{n:02d}_"
        archive.update({key+"clock": clock, key+"events": event, key+"track": ids[ok],
                        key+"measured": actual, key+"truth": truth, key+"common_prefix": placebo})
        losses, factual = {}, {}
        for m, s in signal.items():
            arm_prediction = s[ix]
            delta = arm_prediction[:, -AFTER:]-arm_prediction[:, base, None]
            estimate = delta[0]-delta[1]
            losses[m] = float(np.mean((estimate-truth)**2))
            factual[m] = float(np.mean((delta-response.mean(0))**2))
            archive[key+"trajectory_"+m] = arm_prediction
            archive[key+"contrast_"+m] = estimate
        a, b = word(event[0]), word(event[1])
        previous = [int(t[k]-t[k-1]) if k else None for k in (i, j)]
        free = int(max(first)-BEFORE-min(final)-AFTER-1)
        assert free >= 0
        rows.append(dict(events=event.tolist(), gaps=[list(a), list(b)], matched_cells=int(ok.sum()),
                         prior_intervals=previous, equal_prior_interval=previous[0] is not None
                         and previous[0] == previous[1], separation_unused_minutes=free,
                         prior_training_occurrences={k: [c[a], c[b]] for k, c in train_counts.items()},
                         common_prefix_measured_mse=float(np.mean(placebo**2)),
                         probe_contrast_mse=losses, factual_arm_mean_mse=factual))
    groups = sorted({tuple(r["gaps"][0]) for r in rows})

    def average(which, group_equal):
        sets = [[r for r in rows if tuple(r["gaps"][0]) == g] for g in groups] if group_equal else [rows]
        return {m: float(np.mean([np.mean([r[which][m] for r in group]) for group in sets]))
                for m in signal}

    return dict(pairs=rows, unique_physical_triples=len({k for pair in pairs for k in pair}),
                pair_equal_probe_mse=average("probe_contrast_mse", False),
                gap_multiset_equal_probe_mse=average("probe_contrast_mse", True),
                gap_multiset_equal_factual_mse=average("factual_arm_mean_mse", True)), archive


def main(folder, out):
    paths = {name: folder/(name+".npz") for name in EXPECTED}
    fields = {name: read(path) for name, path in paths.items()}
    pulses = {name: f.times[f.light] for name, f in fields.items()}
    selections = {name: select_pairs(pulses, name) for name in fields}
    out.mkdir(parents=True, exist_ok=True)
    report = {"estimand": "Short-long minus long-short population mean, same complete tracks at disjoint "
              "times. Each arm subtracts its own minute before the final pulse. Score minutes +1..+9.",
              "holdout": "Both ordered consecutive three-pulse words are absent on every fitted day. "
              "One-minute model uses the complete known physical light history and no held-day signal.",
              "support_columns": ["date", "pulses", "minimum_gap", "all_disjoint_pairs", "unseen_pairs",
                                  "unique_gap_multisets", "same_prior_interval_pairs"],
              "registered_support": EXPECTED, "dates": {},
              "field_sha256": {name: sha256(p.read_bytes()).hexdigest() for name, p in paths.items()}}
    for held, field in fields.items():
        others = [f for k, f in fields.items() if k != held]
        params, meta, objectives = fit(others)
        result, archive = evaluate(field, selected_ids(paths[held], field), pulses, *selections[held], params)
        result.update(acquisition_date=EXPECTED[held][0], training_fields=meta, training_objectives=objectives)
        report["dates"][held] = result
        np.savez_compressed(out/("irregular_order_"+held+".npz"), **archive)
    for metric in ("pair_equal_probe_mse", "gap_multiset_equal_probe_mse", "gap_multiset_equal_factual_mse"):
        dates = tuple(report["dates"].values())
        report["date_equal_"+metric] = {m: float(np.mean([d[metric][m] for d in dates])) for m in dates[0][metric]}
    (out/"irregular_order_scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                             allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--irregular", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    main(args.irregular, args.out)
