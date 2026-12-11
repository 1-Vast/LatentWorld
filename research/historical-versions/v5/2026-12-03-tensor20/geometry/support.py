"""Audit the geometry of actual held branch designs. Run with --history <previous history directory>."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def read(history):
    table = history / "GSE289836_barcode_mappings_true_annotated.csv.gz"
    with gzip.open(table, "rt") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["barcode_number"]))
    keys = [key[6:] for key in rows[0] if key.startswith("step2_") and "code" not in key]
    assert len(keys) == 6 and [int(r["barcode_number"]) for r in rows] == list(range(1, 97))
    first = np.array([[int(r["step2_" + k]) for k in keys] for r in rows])
    action = np.array([[int(r["step3_" + k]) for k in keys] for r in rows])
    source = history / "iris_condition_counts.npz"
    with np.load(source) as data:
        counts, n = data["counts"].astype(float), data["n"]
    normalized = np.log1p(10000 * counts / np.maximum(counts.sum(1, keepdims=True), 1))
    return (
        first,
        action,
        normalized,
        n,
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, table)},
    )


def basis(x, tol=1e-9):
    if not len(x):
        return np.empty((0, x.shape[1]))
    _, s, v = np.linalg.svd(x, full_matrices=False)
    return v[s > (s[0] * tol if s[0] else 0)]


def residual(x, v):
    return x - (x @ v.T) @ v


def relative(x, v):
    return np.linalg.norm(residual(x, v), axis=-1) / np.maximum(np.linalg.norm(x, axis=-1), 1e-15)


def interaction(z, a):
    return (z[..., None] * a[..., None, :]).reshape(len(a), -1)


def design(z, a):
    return np.column_stack((a, interaction(z, a)))


def pair_rows(ix, groups, a, y):
    pairs = [(j, k) for (j, k) in itertools.combinations(ix, 2) if groups[j] == groups[k]]
    j, k = np.array(pairs).T
    return groups[j], a[j] - a[k], y[j] - y[k], j, k


def fit(des, y, owners):
    _, idx, cnt = np.unique(owners, return_inverse=True, return_counts=True)
    weight = 1.0 / cnt[idx]
    weight /= weight.sum()
    scale = np.sqrt(weight @ (des**2))
    scale[scale < 1e-8] = 1.0
    x = des / scale
    return (
        np.linalg.solve(
            x.T @ (x * weight[:, None]) + 0.1 * np.eye(x.shape[1]), x.T @ (weight[:, None] * y)
        )
        / scale[:, None]
    )


def rank_one(z, a, ids, ztest, atest):
    """A group subset kills the state factor, its complement kills the action factor."""
    unique = np.unique(ids)
    best = 0.0
    best_vec = np.zeros((z.shape[1], a.shape[1]))
    # At most three linearly independent measured state coordinates. Extra constrained
    # rows can still be redundant, so enumerate even the mathematically degenerate cases.
    for mask in itertools.product((False, True), repeat=len(unique)):
        state_groups = unique[np.array(mask, dtype=bool)]
        keep = np.isin(ids, state_groups)
        u = residual(ztest, basis(z[keep]))
        v = residual(atest, basis(a[~keep]))
        size = np.linalg.norm(u) * np.linalg.norm(v)
        if size > max(best, 1e-9):
            best = size
            best_vec = np.outer(u / np.linalg.norm(u), v / np.linalg.norm(v))
    train = interaction(z, a) @ best_vec.ravel()
    trainmax = np.max(abs(train), initial=0)
    assert trainmax < 1e-7
    assert np.isclose(ztest @ best_vec @ atest, best, atol=1e-8)
    return best, trainmax, best_vec


def width(x):
    # Normalized mean width of a triangle (including a degenerate triangle) in its affine span.
    diffs = x - x[[1, 2, 0]]
    return np.linalg.norm(diffs, axis=1).sum() / 2


def fold(g, h, codes, groups, action, expr, mids, ends, weights_factor):
    train = sorted(set(ends) - {g, h})
    ix = np.concatenate([ends[v] for v in train])
    weights = np.concatenate([np.full(len(ends[v]), 1.0 / len(ends[v])) for v in train])
    genes = np.argsort(-(weights @ expr[ix]), kind="stable")[:64]
    y = expr[:, genes]
    mid = y[[mids[v] for v in train]]
    center = mid.mean(0)
    axes = np.linalg.svd(mid - center, full_matrices=False)[2][:3].T
    zall = np.zeros((len(codes), 3))
    for v in ends:
        zall[v] = (y[mids[v]] - center) @ axes
    gt, a, t, _, _ = pair_rows(ix, groups, action, y)
    nperm = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    scale = np.array([weights_factor, 1.0, 1.0])
    families = {
        "action": a,
        "real": design(zall[gt], a),
        "prefix": design(codes[gt] - codes[train].mean(0), a),
    }
    betas = {k: fit(des, t, gt) for k, des in families.items()}
    bases = {k: basis(des) for k, des in families.items()}
    full = families["real"]
    prod = full[:, 6:]
    prod_res = prod - a @ np.linalg.pinv(a) @ prod
    # Tie each cutoff to the original train interaction scale even after nuisance subtraction.
    _, s, v = np.linalg.svd(prod_res, full_matrices=False)
    isolated = v[s > max(np.linalg.norm(prod, ord=2) * 1e-9, 1e-14)]
    scaled_basis = basis(design(zall[gt] * scale, a))
    rows = []
    witness = None
    for test in (g, h):
        neighbors = sorted(train, key=lambda j: (np.count_nonzero(codes[test] != codes[j]), j))[:2]
        triangle = zall[[test, *neighbors]]
        base_width = width(triangle)
        assert np.isclose(width(triangle @ nperm), base_width)
        _, ast, yst, left, right = pair_rows(ends[test], groups, action, y)
        z = np.repeat(zall[test, None, :], len(ast), axis=0)
        queries = {
            "action": ast,
            "real": design(z, ast),
            "prefix": design(np.tile(codes[test] - codes[train].mean(0), (len(ast), 1)), ast),
        }
        for i in range(len(ast)):
            q = queries["real"][i]
            error = {k: float(np.linalg.norm(queries[k][i] @ betas[k] - yst[i]) / 8) for k in families}
            error["zero"] = float(np.sqrt(np.mean(yst[i] ** 2)))
            rho = {k: float(relative(queries[k][i], bases[k])) for k in families}
            rho["isolated_interaction"] = float(relative(q[6:], isolated))
            null = residual(q, bases["real"])
            mag = np.linalg.norm(null)
            unit = null / mag if mag > 1e-10 else np.zeros_like(null)
            dev = float(abs(full @ unit).max())
            assert dev < 1e-7 and np.isclose(q @ unit, mag, atol=1e-8)
            gap, change, vec = rank_one(zall[gt], a, gt, z[i], ast[i])
            absgap, abschange, absvec = rank_one(zall[groups[ix]], action[ix], groups[ix], z[i], ast[i])
            qs = design(z[i : i + 1] * scale, ast[i : i + 1])[0]
            bs = np.r_[
                betas["real"][:6],
                (betas["real"][6:].reshape(3, 6, 64) / scale[:, None, None]).reshape(18, 64),
            ]
            assert np.allclose(q @ betas["real"], qs @ bs, atol=1e-10)
            name = f"{int(test)}_{int(g+h-test)}_{int(left[i])}_{int(right[i])}"
            row = dict(
                id=name,
                prefix=int(test),
                other=int(g + h - test),
                contrast=[int(left[i]), int(right[i])],
                rmse=error,
                rho=rho,
                width=base_width,
                width_rescaled=float(width(triangle * scale)),
                rho_rescaled=float(relative(qs, scaled_basis)),
                norm_gap=float(mag),
                training_change=dev,
                rank1_gap=float(gap),
                rank1_train_change=float(change),
                rank1_absolute_query_gap=float(absgap),
                rank1_absolute_train_change=float(abschange),
            )
            rows.append(row)
            if witness is None or absgap > witness["absolute_gap"]:
                witness = dict(
                    id=name,
                    absolute_gap=absgap,
                    relative_gap=gap,
                    absolute_train=interaction(zall[groups[ix]], action[ix]).tolist(),
                    query=q[6:].tolist(),
                    unit_absolute_matrix=absvec.tolist(),
                    unit_pairwise_matrix=vec.tolist(),
                    pairwise_train=prod.tolist(),
                    unrestricted_query=q.tolist(),
                    unrestricted_train=full.tolist(),
                    unrestricted_null=unit.tolist(),
                )
    return (
        rows,
        witness,
        dict(
            held=[int(g), int(h)],
            groups=len(train),
            training_pairs=len(a),
            training_endpoints=len(ix),
            rank={k: len(b) for k, b in bases.items()},
            dimension={k: d.shape[1] for k, d in families.items()},
            isolated_rank=len(isolated),
        ),
    )


def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def main(history, out):
    first, act, expr, n, digests = read(history)
    codes, groups = np.unique(first, axis=0, return_inverse=True)
    ismid = (act == -1).all(1)
    mids = {groups[i]: i for i in np.flatnonzero(ismid & (n >= 10))}
    ends = {v: np.flatnonzero((groups == v) & ~ismid & (n >= 10)) for v in mids}
    ends = {v: ix for v, ix in ends.items() if len(ix)}
    branches = [v for v in sorted(ends) if len(ends[v]) >= 2]
    folds = []
    rows = []
    witness = None
    for g, h in itertools.combinations(branches, 2):
        items, w, notes = fold(g, h, codes, groups, act, expr, mids, ends, 10.0)
        rows.extend(items)
        folds.append(notes)
        if witness is None or w["absolute_gap"] > witness["absolute_gap"]:
            witness = w
    records = []
    for prefix in branches:
        rr = [r for r in rows if r["prefix"] == prefix]
        records.append(
            dict(
                id=int(prefix),
                width=np.mean([r["width"] for r in rr]),
                width_rescaled=np.mean([r["width_rescaled"] for r in rr]),
                rho=np.mean([r["rho"]["real"] for r in rr]),
                error=np.mean([r["rmse"]["real"] for r in rr]),
                main_error=np.mean([r["rmse"]["action"] for r in rr]),
            )
        )

    def quant(field):
        return np.quantile(field, [0, 0.25, 0.5, 0.75, 1]).tolist()

    xx = [r["width"] for r in records]
    yy = [r["error"] for r in records]
    corr = spearman(xx, yy)
    perm = [spearman(p, yy) for p in itertools.permutations(xx)]
    summary = dict(
        prefix_count=len(branches),
        evaluations=len(rows),
        distinct_contrasts=len({tuple(r["contrast"]) for r in rows}),
        folds=len(folds),
        rho_quartiles={k: quant([r["rho"][k] for r in rows]) for k in rows[0]["rho"]},
        supported={k: sum(r["rho"][k] < 1e-8 for r in rows) for k in rows[0]["rho"]},
        rmse={
            k: float(
                np.mean([np.mean([r["rmse"][k] for r in rows if r["prefix"] == p]) for p in branches])
            )
            for k in rows[0]["rmse"]
        },
        unit_rank1_pairs_nonzero=sum(r["rank1_gap"] > 1e-8 for r in rows),
        unit_rank1_endpoints_nonzero=sum(r["rank1_absolute_query_gap"] > 1e-8 for r in rows),
        max_absolute_rank1_gap=max(r["rank1_absolute_query_gap"] for r in rows),
        max_pair_rank1_gap=max(r["rank1_gap"] for r in rows),
        largest_train_prediction_change=max(
            max(r["training_change"], r["rank1_train_change"], r["rank1_absolute_train_change"])
            for r in rows
        ),
        max_rescale_rho_change=max(abs(r["rho_rescaled"] - r["rho"]["real"]) for r in rows),
        width_error_rank=corr,
        width_rank_shuffle_two_sided_fraction=float(np.mean(np.abs(perm) >= abs(corr) - 1e-10)),
        rho_error_rank=spearman([r["rho"] for r in records], yy),
        width_rescale_ratio=quant([r["width_rescaled"] / r["width"] for r in rows]),
        rank_one_shared_label_price=float(np.log2(1)),
        square_cut_direct_sum_gap=3.0 - 2 * np.sqrt(2),
    )
    out.mkdir(exist_ok=True, parents=True)
    for name, data in (
        ("scores", dict(inputs=digests, summary=summary, units=records, folds=folds, rows=rows)),
        ("witness", witness),
    ):
        (out / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--out", default=Path(__file__).resolve().parent, type=Path)
    args = parser.parse_args()
    main(args.history, args.out)
