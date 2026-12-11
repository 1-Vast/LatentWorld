"""Cross-plate 24-hour repeatability and RNA prediction within matched cultures."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


FRESH = ("expt_21", "expt_34", "expt_37")
HISTORICAL_DEV = ("expt_43", "expt_44", "expt_45")
METRICS = ("repeat_excess", "prediction_excess", "mse_gain_zero", "mse_gain_stage")


def load_panel(path, feature_file):
    raw = json.loads(feature_file.read_text(encoding="utf-8"))
    genes = raw if isinstance(raw, list) else raw.get("features", raw.get("genes_in_prior_order"))
    if not genes or len(set(genes)) != len(genes):
        raise ValueError("Expected a list of distinct frozen genes")
    with np.load(path, allow_pickle=False) as data:
        index = {str(gene): i for i, gene in enumerate(data["genes"])}
        rep = data["rep"][..., [index[gene] for gene in genes]].astype(float)
        cultures, donors, ids, times, plates = [data[key] for key in (
            "culture_ids", "donor_ids", "ids", "times", "plate_ids")]
    if rep.shape[2] != 2 or not np.all(np.diff(times) == 24):
        raise ValueError("Expected two plate slots at regularly spaced 24-hour observations")
    if len(set(zip(cultures, donors))) != len(donors):
        raise ValueError("Expected one trajectory for each culture and donor")
    present = np.isfinite(rep).all(axis=-1)
    if np.any(np.isfinite(rep).any(axis=-1) != present) or np.any((plates != "") != present):
        raise ValueError("Plate IDs and complete expression profiles must agree")
    values = rep[present]
    if np.any(values.std(axis=-1) <= 0):
        raise ValueError("Cannot standardize a constant plate")
    rep[present] = (values - values.mean(axis=-1, keepdims=True)) / values.std(axis=-1, keepdims=True)
    order = np.argsort(plates, axis=-1)
    return (genes, cultures.astype(str), donors.astype(str), ids.astype(str), times,
            np.take_along_axis(plates, order, axis=-1), np.take_along_axis(rep, order[..., None], axis=2))


def make_blocks(cultures, donors, ids, times, plates, rep):
    eligible, coverage = [], []
    for culture in sorted(set(cultures)):
        for stage in range(len(times) - 2):
            rows = np.flatnonzero(cultures == culture)
            layouts = {}
            both = 0
            for i in rows:
                layout = tuple(plates[i, stage:stage + 2].ravel())
                if "" not in layout and len(set(layout)) == 4:
                    both += 1
                    layouts.setdefault(layout, []).append(i)
            counts = [{"plates": list(layout), "n": len(idx)} for layout, idx in sorted(layouts.items())]
            matched = 0
            for layout, indices in sorted(layouts.items()):
                if len(indices) < 2:
                    continue
                matched += len(indices)
                eligible.append(dict(culture=culture, stage=stage, plates=list(layout),
                                     donors=donors[indices], ids=ids[indices],
                                     x=rep[indices, stage], m=rep[indices, stage + 1]))
            coverage.append(dict(culture=culture, start_h=int(times[stage]), end_h=int(times[stage + 1]),
                                 n_trajectories=len(rows), n_four_plates=both, n_layout_matched=matched,
                                 plate_layouts=counts))
    return eligible, coverage


def fit(blocks, rank, ridge):
    stages = sorted({b["stage"] for b in blocks})
    if not stages:
        return {}, np.empty((0, 0)), np.empty((0, 0))
    references, x_all, y_all, weights = {}, [], [], []
    counts = {c: sum(len(b["x"]) for b in blocks if b["culture"] == c)
              for c in {b["culture"] for b in blocks}}
    for stage in stages:
        selected = [b for b in blocks if b["stage"] == stage]
        cultures = sorted({b["culture"] for b in selected})
        references[stage] = tuple(np.mean([
            np.concatenate([fn(b) for b in selected if b["culture"] == c]).mean(axis=(0, 1))
            for c in cultures], axis=0) for fn in (lambda b: b["x"], lambda b: b["m"] - b["x"]))
    for b in blocks:
        x = b["x"]
        y = b["m"].mean(axis=1, keepdims=True) - x[:, ::-1]
        x_all.append((x - x.mean(axis=0)).reshape(-1, x.shape[-1]))
        y_all.append((y - y.mean(axis=0)).reshape(-1, y.shape[-1]))
        weights.extend([1 / (2 * counts[b["culture"]])] * (2 * len(x)))
    x, y, w = np.vstack(x_all), np.vstack(y_all), np.asarray(weights)
    cov = (x.T * w) @ x
    factor = np.linalg.cholesky(cov + np.eye(len(cov)) * max(1e-12, ridge * np.trace(cov) / len(cov)))
    cross = np.linalg.solve(factor, (x.T * w) @ y)
    _, singular, vt = np.linalg.svd(cross, full_matrices=False)
    axes = vt[:min(rank, int(np.sum(singular > 1e-12)))].T.copy()
    for axis in axes.T:
        axis *= np.sign(axis[np.argmax(np.abs(axis))])
    return references, np.linalg.solve(factor.T, cross @ axes) @ axes.T, axes


def stats(x, m, pred, assumed):
    # Columns: fixed genes or train-only orthonormal directions.
    da, db = m[:, 0] - x[:, 0], m[:, 1] - x[:, 1]
    dc, dd = m[:, 0] - x[:, 1], m[:, 1] - x[:, 0]
    repeat = np.stack((da[:, None] * db[None, :], dc[:, None] * dd[None, :]))
    actual = m.mean(axis=1, keepdims=True) - x[:, ::-1]
    extra = pred - assumed
    matching = np.einsum("ipg,jpg->pijg", extra, actual)
    n = len(x)
    mask = ~np.eye(n, dtype=bool)
    index = np.arange(n)
    permutations = np.array(list(itertools.permutations(range(n))))
    rep_same, pred_same = repeat[:, index, index].mean(1), matching[:, index, index].mean(1)
    rep_other, pred_other = repeat[:, mask].mean(1), matching[:, mask].mean(1)
    # Each orientation uses disjoint measurements. Across orientations the left and right
    # sides share plates, so apply Bonferroni to the two tests instead of permuting their sum.
    p_repeat = (repeat[:, index, permutations].mean(2) >= rep_same[:, None] - 1e-12).mean(1)
    p_prediction = (matching[:, index, permutations].mean(2) >= pred_same[:, None] - 1e-12).mean(1)
    mse = ((actual - pred) ** 2).mean(axis=(0, 1))
    return dict(repeat_excess=(rep_same - rep_other).mean(0), prediction_excess=(pred_same - pred_other).mean(0),
                mse_zero=(actual ** 2).mean(axis=(0, 1)), mse_stage=((actual - assumed) ** 2).mean(axis=(0, 1)),
                mse_model=mse, mse_gain_stage=((actual - assumed) ** 2).mean(axis=(0, 1)) - mse,
                mse_gain_zero=(actual ** 2).mean(axis=(0, 1)) - mse,
                p_repeat_by_orientation=p_repeat, p_prediction_by_orientation=p_prediction,
                p_repeat=np.minimum(1.0, 2 * p_repeat.min(0)),
                p_prediction=np.minimum(1.0, 2 * p_prediction.min(0)))


def evaluate(block, references, coefficient, axes, genes, times):
    stage = block["stage"]
    x, m = block["x"], block["m"]
    origin, drift = references[stage]
    prediction = drift + (x - origin) @ coefficient
    by_gene = stats(x, m, prediction, drift)
    by_axis = stats(x @ axes, m @ axes, prediction @ axes, drift @ axes)
    return dict(culture=block["culture"], start_h=int(times[stage]), end_h=int(times[stage + 1]),
                plate_ids=block["plates"], ids=block["ids"].tolist(), donors=block["donors"].tolist(),
                n=len(x), n_permutations=int(np.prod(np.arange(1, len(x) + 1))),
                gene_metrics={key: v.tolist() for key, v in by_gene.items()},
                axis_metrics={key: v.tolist() for key, v in by_axis.items()},
                mean_gene_metrics={key: float(by_gene[key].mean()) for key in METRICS},
                leading_axis_genes=[[dict(gene=genes[i], loading=float(v[i]))
                                    for i in np.argsort(-np.abs(v), kind="stable")[:8]] for v in axes.T])


def adjust(records):
    # Intersection-union test requires support for both physical repeat and matched prediction.
    family = []
    for record in records:
        for key in ("gene_metrics", "axis_metrics"):
            metric = record[key]
            p = np.maximum(metric["p_repeat"], metric["p_prediction"])
            metric["p_joint"] = p.tolist()
            correction = [None] * len(p)
            metric["p_holm"] = correction
            family.extend((float(pvalue), correction, index) for index, pvalue in enumerate(p))
    running = 0.0
    for k, (pvalue, target, i) in enumerate(sorted(family, key=lambda item: item[0])):
        running = min(1.0, max(running, pvalue * (len(family) - k)))
        target[i] = running
    return len(family)


def summarize(records, bootstrap, seed, metric_names=METRICS):
    culture_data = {c: [r for r in records if r["culture"] == c] for c in sorted({r["culture"] for r in records})}
    donors = {c: {d for r in rows for d in r["donors"]} for c, rows in culture_data.items()}
    components = []
    for c in culture_data:
        overlapping = [g for g in components if any(donors[c] & donors[h] for h in g)]
        components = [g for g in components if g not in overlapping]
        components.append({c}.union(*overlapping))
    sets = [sorted(g) for g in components]
    by_culture = {}
    for culture, rows in culture_data.items():
        intervals = [[r for r in rows if r["start_h"] == t] for t in sorted({r["start_h"] for r in rows})]
        by_culture[culture] = {key: float(np.mean([
            np.average([r["mean_gene_metrics"][key] for r in same_t], weights=[r["n"] for r in same_t])
            for same_t in intervals])) for key in metric_names}
    rng = np.random.default_rng(seed)
    summary = {}
    for key in metric_names:
        scores = {c: values[key] for c, values in by_culture.items()}
        packed = np.array([(sum(scores[c] for c in group), len(group)) for group in sets])
        draws = None
        if len(packed) >= 2 and bootstrap > 0:
            sampled = packed[rng.integers(len(packed), size=(bootstrap, len(packed)))].sum(axis=1)
            draws = sampled[:, 0] / sampled[:, 1]
        summary[key] = {"estimate": float(np.mean(list(scores.values()))) if scores else None,
                        "resampling_range95": np.quantile(draws, [.025, .975]).tolist() if draws is not None else None,
                        "culture_values": scores}
    return dict(n_cultures=len(culture_data), n_donors=len(set.union(set(), *donors.values())),
                n_donor_windows=sum(r["n"] for r in records), n_layout_windows=len(records),
                donor_overlap_components=sets, metrics=summary)


def analyze(args):
    genes, cultures, donors, ids, times, plates, rep = load_panel(args.input, args.features)
    blocks, coverage = make_blocks(cultures, donors, ids, times, plates, rep)
    selected = sorted({b["culture"] for b in blocks}) if args.mode == "loco" else list(FRESH)
    records, folds = [], []
    for i, culture in enumerate(selected):
        if args.mode == "loco":
            dev_cultures = [selected[(i + 1) % len(selected)]]
            excluded_cultures = {culture, *dev_cultures}
            test_donors = set(donors[cultures == culture])
        else:
            dev_cultures = list(HISTORICAL_DEV)
            excluded_cultures = {*FRESH, *dev_cultures}
            test_donors = set(donors[np.isin(cultures, FRESH)])
        used_dev_donors = set(donors[np.isin(cultures, dev_cultures)]) - test_donors
        blocked_donors = test_donors | used_dev_donors
        train = []
        for b in blocks:
            if b["culture"] in excluded_cultures:
                continue
            keep = ~np.isin(b["donors"], list(blocked_donors))
            if keep.sum() >= 2:
                train.append({**b, **{k: b[k][keep] for k in ("x", "m", "donors", "ids")}})
        refs, coef, axes = fit(train, args.rank, args.ridge)
        fold_records = [evaluate(b, refs, coef, axes, genes, times) for b in blocks
                        if b["culture"] == culture and b["stage"] in refs]
        records.extend(fold_records)
        folds.append(dict(held_culture=culture, embargoed_development_cultures=dev_cultures,
                          n_scored_layouts=len(fold_records), train_cultures=sorted({b["culture"] for b in train}),
                          trained_start_hours=[int(times[s]) for s in refs],
                          n_train_donors=len({d for b in train for d in b["donors"]}), axes=axes.tolist()))
    family_size = adjust(records)
    summary = summarize(records, args.bootstrap, args.seed)
    summary["by_start_hour"] = {str(t): summarize([r for r in records if r["start_h"] == t], args.bootstrap, args.seed)
                                for t in times[:-2]}
    return dict(mode=args.mode, input=str(args.input), input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                feature_file=str(args.features), feature_sha256=hashlib.sha256(args.features.read_bytes()).hexdigest(),
                genes=genes, rank=args.rank, ridge=args.ridge, bootstrap=args.bootstrap, seed=args.seed,
                family_size=family_size, summary=summary, folds=folds, coverage=coverage, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("fresh", "loco"), default="loco")
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--ridge", type=float, default=.15)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    if args.rank < 1 or args.ridge < 0 or args.bootstrap < 0:
        parser.error("Expected positive rank and nonnegative ridge/bootstrap")
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"mode": args.mode, "family_size": result["family_size"], **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
