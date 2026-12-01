"""Five fixed-budget D0 -> D2 tests on actual Cuomo populations."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT / "research/2026-12-01-predictive-state"
DATA = ROOT / "datatset/Cuomo 2020"
KS = (2, 4, 8, 16)
REPEATS = 64


def author_matrix(filename, cell_names):
    genes, rows = [], []
    with ZipFile(DATA / f"{filename}.csv.zip") as archive, archive.open(f"{filename}.csv") as file:
        decoded = (line.decode("utf-8-sig") for line in file)
        reader = csv.reader(decoded)
        assert next(reader)[1:] == cell_names
        for _ in range(16):
            gene, *counts = next(reader)
            genes.append(gene)
            rows.append(np.asarray(counts, dtype=np.float64))
    return genes, np.asarray(rows).T


def load():
    source = DATA / "cell_metadata_cols.tsv"
    cells, groups = [], defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        header = ["row_name", *next(reader)]
        ix = [header.index(k) for k in ("cell_name", "donor", "experiment", "day")]
        for row in reader:
            cell, donor, experiment, day = [row[i] for i in ix]
            assert cell == row[0]
            groups[donor, experiment, day].append(len(cells))
            cells.append(cell)
    genes, log = author_matrix("log_normalised_counts", cells)
    raw_genes, raw = author_matrix("raw_counts", cells)
    assert raw_genes == genes
    log *= np.log(2)
    assert np.isfinite(log).all() and (raw >= 0).all() and np.isfinite(raw).all()
    pairs = sorted((d, e) for d, e, day in groups if day == "day0"
                   and min(len(groups.get((d, e, f"day{i}"), [])) for i in (0, 1, 2)) >= 16
                   and len(groups.get((d, e, "day3"), [])) >= 10)
    stages = [[log[groups[d, e, f"day{i}"]] for d, e in pairs] for i in range(3)]
    means = [np.stack([cloud.mean(0) for cloud in stage]) for stage in stages]
    prior = np.load(PRIOR / "panel.npz", allow_pickle=False)
    assert genes == json.loads((PRIOR / "panel.json").read_text())["features"]
    assert [e for d, e in pairs] == prior["experiment"].tolist()
    prior_diff = float(np.max(np.abs(np.stack(means, axis=1) - prior["means"])))
    assert prior_diff < 1e-6
    train = prior["labels"] == "train"
    test = prior["labels"] == "test"
    assert train.sum() == 59 and test.sum() == 18 and (train | test).all()
    assert {d for pair, (d, _) in enumerate(pairs) if train[pair]}.isdisjoint(
        d for pair, (d, _) in enumerate(pairs) if test[pair])
    fractional = np.abs(raw - np.rint(raw)) > 1e-6
    receipt = dict(cells=len(cells), gene_names=genes, stage_cell_counts=[
        [len(s[i]) for s in stages] for i in range(len(pairs))], source_pairs=pairs,
        train=train.tolist(), test=test.tolist(), panel_mean_maxdiff=prior_diff,
        raw_panel_entries=int(raw.size), raw_nonzero_entries=int((raw > 0).sum()),
        raw_fractional_entries=int(fractional.sum()), raw_first_value=float(raw[0, 0]),
        source_panel_sha256=hashlib.sha256((PRIOR / "panel.npz").read_bytes()).hexdigest())
    return stages[0], means, train, test, prior["unit"][test], receipt


def fit_ridge(x, y, noise=None):
    xc, yc = x - x.mean(0), y - y.mean(0)
    regularizer = np.eye(x.shape[1])
    if noise is not None:
        regularizer = regularizer + noise.sum(0)
    w = np.linalg.solve(xc.T @ xc + regularizer, xc.T @ yc)
    return w, y.mean(0) - x.mean(0) @ w


def apply(x, fitted):
    w, bias = fitted
    return x @ w + bias


def summarize(pred, truth, units):
    squared = ((pred - truth) ** 2).mean(-1)
    by_unit = np.stack([np.sqrt(squared[:, units == u].mean(1)) for u in np.unique(units)], axis=1)
    overall = by_unit.mean(1)
    return {"macro_rmse": float(overall.mean()), "unit_rmse": dict(zip(np.unique(units), by_unit.mean(0))),
            "mean_mse": float(squared.mean()), "conditional_draw_rmse_p05_p95":
            np.quantile(overall, [0.05, 0.95]).tolist()}


def run():
    clouds, (mu0, mu1, mu2), train, test, units, source = load()
    ids = np.flatnonzero(test)
    counts = np.array([len(a) for a in clouds])
    covariance = np.stack([np.cov(a.T, ddof=1) for a in clouds])
    rng = np.random.default_rng(9123)
    # Shared prefixes give exact matched draws at all budgets and methods.
    sampled = np.stack([[c[rng.permutation(len(c))[:max(KS)]] for c in (clouds[i] for i in ids)]
                        for _ in range(REPEATS)])
    draws = {k: sampled[:, :, :k].mean(2) for k in KS}
    stage = np.broadcast_to(mu2[train].mean(0), (REPEATS, len(ids), 16))
    y = mu2[test]
    all_genes = np.arange(16)
    perm_rng = np.random.default_rng(2401)
    perms = [perm_rng.permutation(16) for _ in range(4)]
    result = {"input": source, "sampling_seed": 9123, "panel_permutation_seed": 2401,
              "repeats": REPEATS, "test_panel_rows": ids.tolist(), "test_units": units.tolist(),
              "permutations": [v.tolist() for v in perms]}
    loss_arrays, scores = {}, {}

    def add(phase, key, pred):
        if pred.ndim == 2:
            pred = np.broadcast_to(pred, (REPEATS, *pred.shape))
        loss_arrays[f"{phase}__{key}"] = ((pred - y) ** 2).mean(-1)
        scores.setdefault(phase, {})[key] = summarize(pred, y, units)

    def build(cols, target, k=None):
        variance = None
        if k is not None:
            variance = covariance[train][:, cols][:, :, cols] * (1/k - 1/counts[train])[:, None, None]
        return fit_ridge(mu0[train][:, cols], target[train], variance)

    direct = build(all_genes, mu2)
    add("N1", "stage", stage)
    for k, sampled_mu in [*draws.items(), ("full", mu0[test])]:
        add("N1", f"direct_{k}", apply(sampled_mu, direct))
        add("N1", f"persist_{k}", sampled_mu)

    last = fit_ridge(mu1[train], mu2[train])
    for j, permutation in enumerate(perms):
        for m in (4, 8, 16):
            cols = np.sort(permutation[:m])
            location = build(cols, mu2)
            middle = build(cols, mu1)
            for k in KS:
                src = draws[k][:, :, cols]
                add("N2", f"direct_p{j}_g{m}_k{k}", apply(src, location))
                add("N2", f"roll_p{j}_g{m}_k{k}", apply(apply(src, middle), last))

    decomposition = {}
    for label, w, b in (("direct", *direct), ("persistence", np.eye(16), np.zeros(16))):
        residual = ((mu0[test] @ w + b - y) ** 2).mean(-1)
        trace = np.einsum("ij,nim,mj->n", w, covariance[test], w) / y.shape[-1]
        decomposition[label] = {}
        for k in KS:
            extra = (1 / k - 1 / counts[test]) * trace
            measured = ((draws[k] @ w + b - y) ** 2).mean(-1)
            expected = residual + extra
            decomposition[label][k] = {
                "full_residual_mse": float(residual.mean()), "sampling_mse": float(extra.mean()),
                "expected_total_mse": float(expected.mean()), "observed_mse": float(measured.mean()),
                "mc_se": float(measured.mean(1).std(ddof=1) / np.sqrt(REPEATS)),
                "unit_sampling_mse": {u: float(extra[units == u].mean()) for u in np.unique(units)},
                "unit_expected_mse": {u: float(expected[units == u].mean()) for u in np.unique(units)}}
    result["N3"] = decomposition

    add("N4", "stage", stage)
    for k in KS:
        budget_fit = build(all_genes, mu2, k)
        add("N4", f"matched_{k}", apply(draws[k], budget_fit))
        add("N4", f"full_train_{k}", apply(draws[k], direct))

    swap = np.arange(len(ids))
    for unit in np.unique(units):
        sub = np.where(units == unit)[0]
        swap[sub] = np.roll(sub, 1)
    assert np.all(swap != np.arange(len(ids))) and np.array_equal(units[swap], units)
    result["swap_test_index"] = swap.tolist()
    add("N5", "stage", stage)
    add("N5", "direct_full", apply(mu0[test], direct))
    for j, perm in enumerate(perms):
        for k, m in ((2, 16), (4, 8), (8, 4)):
            cols = np.sort(perm[:m])
            loc, mid = build(cols, mu2, k), build(cols, mu1, k)
            for tag, order in (("matched", np.arange(len(ids))), ("swapped", swap)):
                src = draws[k][:, order][:, :, cols]
                add("N5", f"direct_{tag}_p{j}_g{m}_k{k}", apply(src, loc))
                add("N5", f"roll_{tag}_p{j}_g{m}_k{k}", apply(apply(src, mid), last))
    result.update(scores)
    result["loss_matrix_shape"] = [REPEATS, len(ids)]
    result["loss_records"] = len(loss_arrays)
    np.savez_compressed(HERE / "paired-mse.npz", **loss_arrays)
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(loss_arrays)} paired score matrices, {REPEATS} draws x {len(ids)} held-out groups")


if __name__ == "__main__":
    run()
