"""Sustained-treatment RNA continuation on two observed, held ages."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path
import re
import tarfile

import numpy as np


TIMES = (0, 21, 57, 92)


def load_inputs(soft, archive):
    samples = {}
    with gzip.open(soft, "rt", encoding="utf-8") as src:
        for line in src:
            if line.startswith("^SAMPLE = "):
                name = line.split("=", 1)[1].strip()
            if line.startswith("!Sample_title = In-vivo Bulk RNAseq "):
                label = re.search(r"Day(\d+).*Mouse(\d+)\s*$", line)
                if not label:
                    raise ValueError(f"Unresolved day and mouse in GEO for {name}")
                samples[name] = tuple(map(int, label.groups()))
    values = {}
    genes = None
    with tarfile.open(archive, "r:") as tar:
        for member in tar.getmembers():
            sample = Path(member.name).name.split("_", 1)[0]
            if sample not in samples:
                continue
            if not member.isfile() or sample in values:
                raise ValueError("Repeated or unsupported archive record")
            with gzip.open(tar.extractfile(member), "rt", encoding="utf-8") as f:
                assay = []
                for line in f:
                    name, unstranded, *_ = line.rstrip().split("\t")
                    if name not in {"N_unmapped", "N_multimapping", "N_noFeature", "N_ambiguous"}:
                        assay.append((name, int(unstranded)))
            names, counts = zip(*assay)
            if genes is None:
                genes = names
            if names != genes or len(set(names)) != len(names) or min(counts) < 0 or not sum(counts):
                raise ValueError("Invalid common human count axis")
            values[sample] = np.log1p(10000*np.array(counts)/sum(counts))
    if set(values) != set(samples) or len({mouse for _, mouse in samples.values()}) != 15:
        raise ValueError("Official counts and independent recipients disagree")
    by_time = {t: np.stack([values[k] for k, (day, _) in samples.items() if day == t]) for t in TIMES}
    assert [len(by_time[t]) for t in TIMES] == [3, 3, 3, 6]
    return by_time, np.array(genes), samples


def cosine(a, b):
    scale = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a @ b/scale) if scale else None


def advance(state, days, mean0, direction, model):
    if model == "hold":
        return state.copy()
    if model == "direct_linear":
        return state + (days/21)*direction
    limit = mean0 + direction / -np.expm1(-21/model)
    return limit + (state-limit)*np.exp(-days/model)


def mse(actual, predicted):
    return float(np.mean((actual-predicted)**2))


def evaluate(by_time, genes, samples, out):
    out.mkdir(parents=True, exist_ok=True)
    results = []
    maximum = 0.0
    for a, b in product(range(3), repeat=2):
        train0 = np.delete(by_time[0], a, axis=0)
        train21 = np.delete(by_time[21], b, axis=0)
        sel = np.argsort(-np.concatenate([train0, train21]).mean(0), kind="stable")[:2048]
        mean0 = train0[:, sel].mean(0)
        direction = train21[:, sel].mean(0)-mean0
        actual = {t: y[:, sel] for t, y in by_time.items()}
        cut_truth = actual[57].mean(0)
        early = actual[21][b]-actual[0][a]
        next_change = cut_truth-actual[21][b]
        final_change = actual[92].mean(0)-cut_truth
        row = {"held_day0": a, "held_day21": b,
               "early_direction_cosine": {"0_21": cosine(direction, early),
                                          "21_57": cosine(direction, next_change),
                                          "57_92": cosine(direction, final_change)},
               "day92_individual_cosine_vs_day57_mean": [cosine(direction, x-cut_truth) for x in actual[92]],
               "models": {}}
        arrays = {"genes": genes[sel], "start": mean0, "direction": direction,
                  "cut_truth": cut_truth, "targets57": actual[57], "targets92": actual[92]}
        for model in ("hold", "direct_linear", 14, 28, 56):
            name = model if isinstance(model, str) else f"tau_{model}d"
            cut = advance(mean0, 57, mean0, direction, model)
            end = advance(cut, 35, mean0, direction, model)
            updated = advance(cut_truth, 35, mean0, direction, model)
            full = advance(mean0, 92, mean0, direction, model)
            maximum = max(maximum, float(np.max(abs(full-end))))
            row["models"][name] = {"day57_endpoint_mse": mse(actual[57], cut),
                                   "day92_endpoint_mse_open": mse(actual[92], end),
                                   "day92_endpoint_mse_updated": mse(actual[92], updated),
                                   "late_change_mse_open": mse(final_change, end-cut),
                                   "late_change_mse_updated": mse(final_change, updated-cut_truth)}
            arrays[f"cut_{name}"] = cut
            arrays[f"forecast_{name}"] = end
            arrays[f"updated_{name}"] = updated
        results.append(row)
        np.savez_compressed(out/f"fold_{a}_{b}.npz", **arrays)
    assert maximum < 1e-10
    overall = {name: {metric.replace("_mse", "_rmse"): float(np.sqrt(np.mean([
        r["models"][name][metric] for r in results
    ]))) for metric in measures} for name, measures in results[0]["models"].items()}
    evidence = {"sample_days_and_mice": samples, "n_shared_human_genes": len(genes),
                "max_same_action_composition_error": maximum, "aggregate": overall, "folds": results}
    (out/"scores.json").write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("soft", "archive", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(*load_inputs(args.soft, args.archive), args.out)
