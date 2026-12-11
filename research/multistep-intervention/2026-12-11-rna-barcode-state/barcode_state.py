"""Test added value of midpoint RNA for measured later gDNA composition."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.special import rel_entr, softmax


ACTIONS = ("Cis", "CoCl2", "DabTram")
GENES = 128
RANK = 3
SPLITS = 5


def inputs(rna, gdna):
    with (rna / "groups.tsv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    gene_names = (rna / "genes.txt").read_text(encoding="utf-8").splitlines()
    if len(gene_names) != len(set(gene_names)):
        raise ValueError("Midpoint RNA gene axis is not unique")
    data = np.memmap(rna / "umi.i32", mode="r", dtype="<i4", shape=(len(rows), 2, len(gene_names)))
    if data.nbytes != (rna / "umi.i32").stat().st_size or np.any(data < 0):
        raise ValueError("Invalid raw midpoint half-count dimensions or values")
    with np.load(gdna, allow_pickle=False) as f:
        library = {name: row for name, row in zip(f["labels"], f["reads"])}
        clones = f["genes"].astype(str)
    if len(clones) != len(set(clones)):
        raise ValueError("Genomic barcodes are not unique")
    lookup = {clone: i for i, clone in enumerate(clones)}
    prefix_names = {a.lower(): a for a in ACTIONS}
    raw = np.stack([library[name] for name in ACTIONS])
    baseline = library["FirstSample"]
    q = np.log((raw+0.5)/(raw.sum(1, keepdims=True)+0.5*len(clones)))
    q0 = np.log((baseline+0.5)/(baseline.sum()+0.5*len(clones)))
    rna_indices = []
    gdna_indices = []
    prefix_indices = []
    seen_keys = set()
    for idx, row in enumerate(rows):
        name = prefix_names[row["prefix"]]
        clone = row["clone"]
        if (name, clone) in seen_keys or min(int(row["left"]), int(row["right"])) < 2:
            raise ValueError("Duplicate RNA cut group or insufficient disjoint observations")
        seen_keys.add((name, clone))
        p = ACTIONS.index(name)
        if clone not in lookup or raw[p, lookup[clone]] < 10:
            continue
        rna_indices.append(idx)
        gdna_indices.append(lookup[clone])
        prefix_indices.append(p)
    selected = np.array(gdna_indices)
    prefixes = np.array(prefix_indices)
    hashed = sorted(set(clones[selected]), key=lambda name: sha256(name.encode()).digest())
    folds = {name: i % SPLITS for i, name in enumerate(hashed)}
    targets = np.full((len(selected), len(ACTIONS)), -1, dtype=np.int64)
    for prefix, action in product(range(len(ACTIONS)), repeat=2):
        if prefix == action == 2:
            continue  # Actual 17.5-day sample, excluded from the 28-day primary comparison.
        mask = prefixes == prefix
        targets[mask, action] = library[ACTIONS[prefix] + "to" + ACTIONS[action]][selected[mask]]
    cut_mass = q[prefixes, selected]
    baseline_mass = q0[selected]
    base_features = np.column_stack([baseline_mass, cut_mass, (q[:, selected]-baseline_mass).T])
    counts = data[rna_indices]
    depths = counts.sum(2)
    if np.any(depths <= 0):
        raise ValueError("Non-expressing RNA half")
    return {"counts": counts, "depths": depths, "genes": np.array(gene_names),
            "clones": clones[selected], "prefixes": prefixes,
            "fold": np.array([folds[name] for name in clones[selected]]), "gDNA": base_features,
            "targets": targets, "cut": cut_mass, "start": baseline_mass,
            "fraction_cut_mass": {ACTIONS[p]: float(raw[p, selected[prefixes == p]].sum()/raw[p].sum())
                                  for p in range(len(ACTIONS))}, "all_rna_groups": len(rows)}


def centered(values):
    return values - values.mean(0, keepdims=True)


def subspaces(views, outcome, prefixes, train):
    cross = []
    for action in range(len(ACTIONS)):
        pairs = []
        for prefix in np.unique(prefixes[train]):
            mask = train & (prefixes == prefix) & (outcome[:, action] >= 0)
            if mask.sum() >= 2:
                y = centered(np.log(outcome[mask, action]+0.5))
                pairs.append(np.stack([centered(x[mask]).T @ y / len(y) for x in views]))
        if not pairs:
            raise ValueError("Each suffix requires a supported training route")
        cross.append(np.mean(pairs, axis=0))
    a, b = np.stack(cross, axis=2)
    average = (a+b)/2
    current = np.mean(views, axis=0)
    covariance = []
    for prefix in np.unique(prefixes[train]):
        group = centered(current[train & (prefixes == prefix)])
        covariance.append(group.T @ group / len(group))
    matrices = {"rna_pca": np.mean(covariance, axis=0), "rna_future": average @ average.T,
                "rna_repeated": (a @ b.T + b @ a.T)/2}
    spaces = {}
    for name, cov in matrices.items():
        scale, axes = np.linalg.eigh(cov)
        # There are at most three independent action covariance columns.
        top = axes[:, -RANK:][:, ::-1]
        spaces[name] = (top, scale[-RANK:][::-1])
    return spaces


def fit_rate(features, targets, cut, prefixes, train, action, alpha):
    groups = []
    for prefix in np.unique(prefixes[train]):
        mask = train & (prefixes == prefix) & (targets[:, action] >= 0)
        if mask.sum() >= 2:
            response = np.log(targets[mask, action]+0.5)-cut[mask]
            groups.append((centered(features[mask]), centered(response)))
    x = np.concatenate([a/np.sqrt(len(a)*len(groups)) for a, _ in groups])
    y = np.concatenate([b/np.sqrt(len(b)*len(groups)) for _, b in groups])
    scale = np.maximum(np.linalg.norm(x, axis=0), 0.1)
    z = x/scale
    penalty = np.full(z.shape[1], 0.5)
    penalty[5:] = alpha
    return np.linalg.solve(z.T @ z + np.diag(penalty), z.T @ y)/scale


def tune_full(features, targets, cut, prefixes, train, fold, action):
    candidates = (0.1, 0.5, 2.0, 8.0, 32.0)
    errors = {strength: [] for strength in candidates}
    for test_fold in np.unique(fold[train]):
        permitted = train & (fold != test_fold)
        checks = []
        for p in np.unique(prefixes[train]):
            mask = train & (fold == test_fold) & (prefixes == p) & (targets[:, action] >= 0)
            if mask.sum() >= 2:
                response = np.log(targets[mask, action]+0.5)-cut[mask]
                checks.append((centered(features[mask]), centered(response)))
        for strength in candidates:
            coef = fit_rate(features, targets, cut, prefixes, permitted, action, strength)
            errors[strength].extend(float(np.mean((design @ coef - value)**2)) for design, value in checks)
    if not all(errors.values()):
        raise ValueError("No within-training clone split can tune the full direct comparator")
    return min(candidates, key=lambda alpha: np.mean(errors[alpha]))


def matched_swap(masses):
    order = np.argsort(masses, kind="stable")
    result = np.empty(len(order), dtype=int)
    limit = len(order) if len(order) % 2 == 0 else len(order)-3
    pairs = order[:limit].reshape(-1, 2)
    result[pairs] = pairs[:, ::-1]
    if limit != len(order):
        result[order[limit:]] = np.roll(order[limit:], 1)
    if np.any(result == np.arange(len(result))):
        raise ValueError("An RNA swap left a clone matched to itself")
    return result


def jensen_shannon(pred, observed):
    middle = (pred+observed)/2
    return float(np.sum(rel_entr(pred, middle)+rel_entr(observed, middle))/2)


def score(log_predictions, counts, actions):
    n = len(log_predictions)
    truth = {a: np.log(counts[:, a]+0.5) for a in actions}
    dd = []
    branch = []
    for a, b in combinations(actions, 2):
        err = centered((log_predictions[:, a]-log_predictions[:, b])-(truth[a]-truth[b]))
        dd.append(float(2*n/(n-1)*np.mean(err**2)))
        actual_diff = (softmax(truth[a])-softmax(truth[b]))
        predicted_diff = softmax(log_predictions[:, a])-softmax(log_predictions[:, b])
        branch.append(float(np.abs(predicted_diff-actual_diff).sum()/2))
    jsd = [jensen_shannon(softmax(log_predictions[:, a]), counts[:, a]/counts[:, a].sum()) for a in actions]
    return {"double_difference_mse": float(np.mean(dd)), "branch_total_variation": float(np.mean(branch)),
            "composition_jsd": float(np.mean(jsd))}


def advance(log_mass, state, rates, days):
    return log_mass + (days/28) * (state @ rates)


def evaluate(data, out):
    out.mkdir(parents=True, exist_ok=True)
    records = []
    depth = data["depths"]
    raw = data["counts"]
    prefixes, fold, target = data["prefixes"], data["fold"], data["targets"]
    base = data["gDNA"]
    for p, k in product(range(len(ACTIONS)), range(SPLITS)):
        train = (fold != k) & (prefixes != p)
        test = (fold == k) & (prefixes == p)
        if test.sum() < 3:
            continue
        selected = np.argsort(-(raw[train]/depth[train,:,None]).mean((0, 1)), kind="stable")[:GENES]
        views = np.log1p(raw[:, :, selected]/depth[:, :, None]*10000).transpose(1, 0, 2)
        scalers = np.maximum(views[:, train].mean(0).std(0), 0.2)
        views = (views - views[:, train].mean((0, 1))) / scalers
        spaces = subspaces(views, target, prefixes, train)
        rna = views.mean(0)
        projections = {name: rna @ axis for name, (axis, _) in spaces.items()}
        projections["rna_full_direct"] = rna
        actions = [a for a in range(len(ACTIONS)) if a != p or p != 2]
        log_predictions = {
            "pretreatment_carry": np.repeat(data["start"][test, None], 3, axis=1),
            "cut_carry": np.repeat(data["cut"][test, None], 3, axis=1),
        }
        swapped = matched_swap(data["cut"][test])
        coefficients = {}
        regularization = {}
        encoded = {}
        all_features = {"gdna": base} | {name: np.column_stack([base, z]) for name, z in projections.items()}
        for name, x in all_features.items():
            alpha = [tune_full(x, target, data["cut"], prefixes, train, fold, a)
                     for a in range(len(ACTIONS))] if name == "rna_full_direct" else [0.5]*len(ACTIONS)
            weights = np.column_stack([fit_rate(x, target, data["cut"], prefixes, train, a, strength)
                                       for a, strength in enumerate(alpha)])
            coefficients[name] = weights
            regularization[name] = alpha
            # The same encoded cut is queried under every action with no re-encoding.
            encoded[name] = x[test]
            log_predictions[name] = advance(data["cut"][test, None], encoded[name], weights, 28)
            if name == "rna_repeated":
                wrong = np.column_stack([base[test], projections[name][test][swapped]])
                log_predictions["rna_repeated_swap"] = advance(data["cut"][test, None], wrong, weights, 28)
        measured = target[test]
        records.append({"prefix": ACTIONS[p], "fold": int(k), "n_train": int(train.sum()),
                        "n_test": int(test.sum()), "observed_zeros": int((measured[:, actions] == 0).sum()),
                        "rna_direction_eigenvalues": {name: val.tolist() for name, (_, val) in spaces.items()},
                        "ridge": regularization,
                        "metrics": {name: score(y, measured, actions) for name, y in log_predictions.items()}})
        np.savez_compressed(out/f"fold_{p}_{k}.npz", clone=data["clones"][test], observed=measured,
                            actions=np.array(actions), genes=data["genes"][selected], swap=swapped,
                            log_cut=data["cut"][test], log_start=data["start"][test],
                            **{f"state_{name}": x for name, x in encoded.items()},
                            **{f"forecast_{name}": y for name, y in log_predictions.items()},
                            **{f"parameters_{name}": y for name, y in coefficients.items()},
                            **{f"axes_{name}": coeff for name, (coeff, _) in spaces.items()})
    summary = {}
    for name in (*ACTIONS, "all"):
        subset = [row for row in records if name in ("all", row["prefix"])]
        summary[name] = {}
        for model, measures in records[0]["metrics"].items():
            item = {metric: float(np.mean([r["metrics"][model][metric] for r in subset])) for metric in measures}
            item["double_difference_rmse"] = float(np.sqrt(item.pop("double_difference_mse")))
            summary[name][model] = item
    coverage = {"n_rna_groups_before_gdna_cutoff": data["all_rna_groups"], "n_eligible_groups": len(prefixes),
                "n_eligible_clones": int(len(set(data["clones"]))),
                "n_groups_by_prefix": {a: int((prefixes == i).sum()) for i, a in enumerate(ACTIONS)},
                "n_routes": int(sum(2 if i == 2 else 3 for i in range(len(ACTIONS)))),
                "cut_mass_fraction": data["fraction_cut_mass"]}
    (out/"scores.json").write_text(json.dumps({"coverage": coverage, "aggregate": summary, "folds": records},
                                             indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rna", type=Path)
    parser.add_argument("gdna", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(inputs(args.rna, args.gdna), args.out)
