"""Evaluate RNA and a disjoint ADT panel in nested leave-site/donor-out folds."""
import argparse
import json
from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from extract_adt import HERE, PREVIOUS


# T, NK, B, monocytes, dendritic-associated, myeloid, platelets, immature-associated.
ADT_GROUPS = (
    ("CD3", "CD2", "CD5"), ("CD56", "CD335", "CD94"),
    ("CD19", "CD20", "CD22"), ("CD14", "CD64", "CD115"),
    ("CD11c", "CD1c", "CD123"), ("CD16", "CD88", "LOX-1"),
    ("CD41", "CD42b", "CD62P"), ("CD49f", "CD71", "CD38"),
)
METHODS = {"RNA24": (24, 0), "RNA16_ADT8": (16, 8), "ADT24": (0, 24), "ADT8": (0, 8), "RNA384": (384, 0)}
PENALTIES = (0.001, 0.01, 0.1, 1.0)


def load():
    with np.load(PREVIOUS / "bmmc.npz") as old, np.load(HERE / "adt_counts.npz") as raw:
        names = old["proteins"]
        assert np.array_equal(names, raw["proteins"]) and np.array_equal(old["rows"], raw["rows"])
        allowed = {name for group in ADT_GROUPS for name in group}
        lookup = {name: i for i, name in enumerate(names)}
        panel = [lookup[name] for group in ADT_GROUPS for name in group]
        targets = [i for i, name in enumerate(names) if name not in allowed]
        assert len(set(panel)) == 24 and len(targets) == 110
        counts = raw["counts"]
        target_counts = counts[:, targets].astype(np.float64)
        outcomes = {
            "log_count": np.log1p(target_counts),
            "target_only_library": np.log1p(1000 * target_counts / np.maximum(1, target_counts.sum(axis=1, keepdims=True))),
        }
        return (old["rna"].astype(np.float64), np.log1p(counts[:, panel].astype(np.float64)),
                outcomes, old["site"], old["donor"], old["rows"], old["genes"], names[panel], names[targets])


def split(site, donor, eligible, held_site):
    test = eligible[site[eligible] == held_site]
    train = eligible[(site[eligible] != held_site) & ~np.isin(donor[eligible], donor[test])]
    assert len(test) > 0 and len(train) > 0 and not set(donor[train]) & set(donor[test])
    return train, test


def scale(x, train):
    center = x[train].mean(axis=0)
    sd = x[train].std(axis=0)
    return (x - center) / np.where(sd > 1e-8, sd, 1.0)


def ridge(x, y, penalty):
    xmean = x.mean(axis=0)
    ymean = y.mean(axis=0)
    centered = x - xmean
    gram = centered.T @ centered / len(x)
    gram.flat[:: len(gram) + 1] += penalty
    coef = cho_solve(cho_factor(gram), centered.T @ (y - ymean) / len(x))
    return coef, ymean - xmean @ coef


def choose_genes(rna, adt, y, train, n_genes, rule):
    if n_genes == 0:
        return np.empty(0, dtype=int)
    x = rna[train]
    if rule == "variance":
        score = x.var(axis=0)
    else:
        x = scale(x, np.arange(len(x)))
        target = y[train] - y[train].mean(axis=0)
        if rule == "conditional" and adt.shape[1]:
            observed = scale(adt[train], np.arange(len(x)))
            residuals = np.column_stack((x, target))
            weights, bias = ridge(observed, residuals, 0.01)
            residuals -= observed @ weights + bias
            x = scale(residuals[:, : x.shape[1]], np.arange(len(x)))
            target = residuals[:, x.shape[1]:]
        score = np.square(x.T @ target / len(x)).mean(axis=1)
    return np.argsort(-score, kind="stable")[:n_genes]


def design(rna, adt, y, train, method, rule, basis, load_only=False, variance_adt=False):
    n_genes, n_adt = METHODS[method]
    adt_cols = np.arange(0, 24, 3) if n_adt == 8 else np.arange(n_adt)
    if variance_adt:
        adt_cols = np.argsort(-adt[train].var(axis=0), kind="stable")[:n_adt]
    observed = adt[:, adt_cols]
    gene_cols = choose_genes(rna, observed, y, train, n_genes, rule)
    if load_only:
        observed = observed.mean(axis=1, keepdims=True)
    x = features(rna[:, gene_cols], observed, train, basis)
    return x, gene_cols, adt_cols


def features(rna, observed, train, basis):
    x = scale(np.column_stack((rna, observed)), train)
    if basis == "linear":
        return x
    clipped = np.clip(x, -4, 4)
    terms = [x, clipped ** 2]
    if basis in ("within", "cross"):
        a, b = np.triu_indices(x.shape[1], k=1)
        if basis == "within":
            same = (a < rna.shape[1]) == (b < rna.shape[1])
            a, b = a[same], b[same]
        terms.append(clipped[:, a] * clipped[:, b])
    return scale(np.column_stack(terms), train)


def scores(mse, donor):
    return {name: float(np.sqrt(mse[donor == name].mean())) for name in np.unique(donor)}


def evaluate(rna, adt, y, donor, outer_train, inner_folds, method, rules, bases, load_only=False, variance_adt=False):
    grid = list(product(rules, bases, PENALTIES))
    errors = [[] for _ in grid]
    for train, dev in inner_folds:
        for i, (rule, basis, penalty) in enumerate(grid):
            if i % len(PENALTIES) == 0:
                x, _, _ = design(rna, adt, y, train, method, rule, basis, load_only, variance_adt)
            coef, bias = ridge(x[train], y[train], penalty)
            mse = np.square(x[dev] @ coef + bias - y[dev]).mean(axis=1)
            errors[i].append(float(np.mean(list(scores(mse, donor[dev]).values()))))
    table = [dict(rule=rule, basis=basis, penalty=penalty, inner_site_rmse=values, dev_rmse=float(np.mean(values)))
             for (rule, basis, penalty), values in zip(grid, errors)]
    winner = min(table, key=lambda row: row["dev_rmse"])
    x, genes, proteins = design(rna, adt, y, outer_train, method, winner["rule"], winner["basis"], load_only, variance_adt)
    coef, bias = ridge(x[outer_train], y[outer_train], winner["penalty"])
    return table, winner, genes, proteins, coef, bias, x @ coef + bias


def shuffled_within_load(observed, test, donor):
    shuffled = observed.copy()
    for name in np.unique(donor[test]):
        group = test[donor[test] == name]
        ordered = group[np.argsort(observed[group].mean(axis=1), kind="stable")]
        for band in np.array_split(ordered, 10):
            shuffled[band] = observed[np.roll(band, len(band) // 2)]
    return shuffled


def run(max_stage, development_only):
    rna, adt, outcomes, site, donor, rows, gene_names, adt_names, target_names = load()
    sites = np.unique(site)
    records = {"target_names": target_names.tolist(), "adt_groups": ADT_GROUPS, "endpoints": {}}
    evidence = dict(rows=rows, donor=donor, site=site)
    for endpoint, y in outcomes.items():
        records["endpoints"][endpoint] = {}
        for held_site in sites:
            train, test = split(site, donor, np.arange(len(site)), held_site)
            inner_sites = np.unique(site[train])
            inner_folds = [split(site, donor, train, inner) for inner in inner_sites]
            fold = {"train_n": len(train), "test_n": len(test), "train_donors": np.unique(donor[train]).tolist(),
                    "dev_sites": inner_sites.tolist(), "models": {}}
            records["endpoints"][endpoint][held_site] = fold
            if not development_only:
                mse = np.square(y[train].mean(axis=0) - y[test]).mean(axis=1)
                add_result(fold, evidence, endpoint, held_site, "mean", {}, mse, donor[test])
            for method in METHODS:
                phases = [("variance",)]
                if max_stage >= 2 and METHODS[method][0]:
                    rules = ("variance", "supervised", "conditional") if method == "RNA16_ADT8" else ("variance", "supervised")
                    phases.append(rules)
                bases = ("linear",)
                rule = "variance"
                for stage in range(1, max_stage + 1):
                    if stage == 2:
                        rules = phases[-1]
                    elif stage == 3 and method != "RNA384":
                        bases = ("linear", "quadratic", "within", "cross") if method == "RNA16_ADT8" else ("linear", "quadratic", "within")
                        rules = (rule,)
                    else:
                        rules = (rule,)
                    name = f"r{stage}_{method}"
                    table, winner, genes, proteins, coef, bias, pred = evaluate(
                        rna, adt, y, donor, train, inner_folds, method, rules, bases)
                    rule = winner["rule"]
                    model = {"grid": table, "selected": winner, "genes": gene_names[genes].tolist(),
                             "adt": adt_names[proteins].tolist()}
                    mse = None if development_only else np.square(pred[test] - y[test]).mean(axis=1)
                    add_result(fold, evidence, endpoint, held_site, name, model, mse, donor[test])
                    if stage == 1 and method == "RNA16_ADT8":
                        alt, alt_win, alt_genes, alt_proteins, _, _, alt_pred = evaluate(
                            rna, adt, y, donor, train, inner_folds, method, (rule,), bases, variance_adt=True)
                        alt_model = {"grid": alt, "selected": alt_win, "genes": gene_names[alt_genes].tolist(),
                                     "adt": adt_names[alt_proteins].tolist(), "adt_selection": "variance"}
                        mse = None if development_only else np.square(alt_pred[test] - y[test]).mean(axis=1)
                        add_result(fold, evidence, endpoint, held_site, "r1_RNA16_ADT8_var_adt", alt_model, mse, donor[test])
                    if stage == 3 and method == "RNA16_ADT8":
                        control = [entry for entry in table if entry["basis"] != "cross"]
                        best_no_cross = min(control, key=lambda entry: entry["dev_rmse"])
                        x = features(rna[:, genes], adt[:, proteins], train, best_no_cross["basis"])
                        weights, intercept = ridge(x[train], y[train], best_no_cross["penalty"])
                        model = {"grid": control, "selected": best_no_cross, "genes": gene_names[genes].tolist(),
                                 "adt": adt_names[proteins].tolist()}
                        mse = None if development_only else np.square(x[test] @ weights + intercept - y[test]).mean(axis=1)
                        add_result(fold, evidence, endpoint, held_site, "r3_RNA16_ADT8_no_cross", model, mse, donor[test])
                        table, load_win, load_genes, load_proteins, _, _, load_pred = evaluate(
                            rna, adt, y, donor, train, inner_folds, method, (rule,), bases, load_only=True)
                        model = {"grid": table, "selected": load_win, "genes": gene_names[load_genes].tolist(),
                                 "adt": adt_names[load_proteins].tolist(), "adt_aggregation": "mean_log_count"}
                        mse = None if development_only else np.square(load_pred[test] - y[test]).mean(axis=1)
                        add_result(fold, evidence, endpoint, held_site, "r3_RNA16_ADT8_load", model, mse, donor[test])
                        if not development_only:
                            permuted = shuffled_within_load(adt[:, proteins], test, donor)
                            x = features(rna[:, genes], permuted, train, winner["basis"])
                            mse = np.square(x[test] @ coef + bias - y[test]).mean(axis=1)
                            add_result(fold, evidence, endpoint, held_site, "r3_RNA16_ADT8_shuffled", {}, mse, donor[test])
    prefix = f"development-{max_stage}" if development_only else "results"
    (HERE / f"{prefix}.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    if not development_only:
        np.savez_compressed(HERE / "cell_errors.npz", **evidence)


def add_result(fold, evidence, endpoint, site, name, model, mse, donor):
    if mse is not None:
        model["test_donor_rmse"] = scores(mse, donor)
        model["test_site_rmse"] = float(np.mean(list(model["test_donor_rmse"].values())))
        evidence[f"{endpoint}/{site}/{name}"] = mse
    fold["models"][name] = model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    run(args.stage, args.development_only)
