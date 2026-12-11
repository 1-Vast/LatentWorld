"""Project one frozen action-conditioned RNA flow onto measured-query subspaces."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy import sparse

from strict_flow import balanced_route, design, fit_direct, metrics
from verify_wm import ridge


def top_axis(covariance):
    _, vectors = np.linalg.eigh(covariance)
    return vectors[:, -1:]


def projector(axis):
    result = np.zeros((7, 3 + axis.shape[1]))
    result[:3, :3] = np.eye(3)
    result[3:, 3:] = axis
    return result


def transform(rho, shift, q):
    generator = np.log(rho)
    drift_scale = np.ones_like(generator)
    np.divide(generator, np.expm1(generator), out=drift_scale, where=generator != 0)
    drift = shift * drift_scale
    block = np.zeros((q.shape[1] + 1, q.shape[1] + 1))
    block[:-1, :-1] = q.T @ (generator[:, None] * q)
    block[-1, :-1] = drift @ q
    half, full = expm(block / 2), expm(block)
    np.testing.assert_allclose(half @ half, full, atol=1e-12, rtol=0)
    qproj = q @ q.T
    leakage = np.linalg.norm((np.eye(7) - qproj) @ (generator[:, None] * q))
    drift_residual = np.linalg.norm(drift - drift @ qproj)
    return full[:-1, :-1], full[-1, :-1], float(leakage), float(drift_residual)


def trained_state(f, counts):
    cuts = f["train_source"]
    train_raw = counts[cuts][:, f["panel_index"]].toarray()
    src, dst, routes = (f[key] for key in ("train_start_rows", "train_target_rows", "train_route"))
    prefix_of = {}
    for s, route in zip(src, routes):
        prefix_of[int(s)] = route.split("to")[0]
    # Some training cuts are not in any retained transition. Match each source
    # row to its original prefix before applying the stored observation map.
    prefixes = f["prefix_names"].tolist()
    labels = np.array([prefix_of.get(int(s), "") for s in cuts])
    keep = np.isin(labels, prefixes)
    ids = {int(r): i for i, r in enumerate(cuts) if keep[i]}
    labels, x = labels[keep], train_raw[keep]
    lookup = np.array([prefixes.index(p) for p in labels])
    template = f["prefix_means"][lookup]
    s0 = (template[:, 16:] - f["readout_mean"]) @ f["branch_decoder"]
    centered = x - template
    a, b = centered[:, :16:2], centered[:, 1:16:2]
    correction = ridge(f, "branch_A", a) + ridge(f, "branch_B", b - ridge(f, "B_given_A", a))
    relevant_index = {key: i for i, key in enumerate(ids)}
    cut_lookup = np.array([relevant_index[int(r)] for r in src])
    return s0, correction, labels, relevant_index, cut_lookup


def bases(f, counts, correction, labels, index):
    res = correction[:, 3:].copy()
    for label in np.unique(labels):
        where = labels == label
        res[where] -= res[where].mean(0)
    cov = (res.T * balanced_route(labels)) @ res
    kernel_gram, target_gram, pairs = [], [], []
    train_routes = set(f["train_route"])
    cols = f["panel_index"][16:]
    for key in f.files:
        if not key.startswith("constraint_sources_"):
            continue
        pair = key.removeprefix("constraint_sources_")
        a, b = pair.split("__")
        assert {a, b}.issubset(train_routes)
        left, right = a.split("to")[1], b.split("to")[1]
        delta = f["branch_" + left + "_rho"][3:] - f["branch_" + right + "_rho"][3:]
        kernel_gram.append(np.diag(delta**2))
        recorded = f[key]
        target = f["constraint_targets_" + pair]
        observed = counts[target[:, 0]][:, cols].toarray() - counts[target[:, 1]][:, cols].toarray()
        x = res[[index[int(s)] for s in recorded]]
        cross = (x - x.mean(0)).T @ (observed - observed.mean(0)) / len(x)
        target_gram.append(cross @ cross.T)
        pairs.append(pair)
    if not pairs:
        raise ValueError("No training pair supports a branch-conditioned comparison")
    objects = {"static": cov, "model_query": cov @ np.mean(kernel_gram, axis=0) @ cov,
               "real_query": np.mean(target_gram, axis=0)}
    projections = {label: projector(top_axis(mat)) for label, mat in objects.items()}
    projections["mean3"] = projector(np.empty((4, 0)))
    projections["full7"] = np.eye(7)
    return projections, objects, pairs


def open_fold(f, counts, held, index, loss_rows):
    s0, correction, prefix, train_pos, tr = trained_state(f, counts)
    projections, matrices, known_pairs = bases(f, counts, correction, prefix, train_pos)
    src, dst, routes = (f[key] for key in ("train_start_rows", "train_target_rows", "train_route"))
    suffixes = np.array([route.split("to")[1] for route in routes])
    target_cols = f["panel_index"][16:]
    g_end = counts[dst][:, target_cols].toarray()
    g_start = counts[src][:, target_cols].toarray()
    target = np.column_stack((g_end, g_end - g_start))
    w = balanced_route(routes)
    D, center = f["branch_decoder"], f["readout_mean"]
    prior, updated = (f["branch_" + k + "_cut"] for k in ("0", "AB"))
    donor = f["donor_index"]
    present = donor >= 0
    assert np.all(f["test_first"][donor[present]] == f["test_first"][present])
    swapped = np.full_like(prior, np.nan)
    swapped[present] = prior[present] + updated[donor[present]] - prior[donor[present]]
    donors, idpos = f["test_clone"], {s: i for i, s in enumerate(f["test_source"])}
    levels = f["prefix_names"]
    controls, transitions, tests, archive, attention = {}, {}, {}, {}, {}
    for label, q in projections.items():
        if label not in ("mean3", "full7"):
            for budget, state in (("0", s0), ("AB", s0 + correction)):
                controls[label, budget] = fit_direct(
                    design(prefix[tr], suffixes, (state @ q)[tr], levels, False),
                    target, w, archive, label + "_direct_" + budget, .1)
        for a in np.unique(suffixes):
            transitions[label, a] = transform(f[f"branch_{a}_rho"], f[f"branch_{a}_shift"], q)
        attention[label] = {a: list(transitions[label, a][2:]) for a in sorted(set(suffixes))}
        archive[label + "_projection"] = q
    archive.update({f"matrix_{k}": v for k, v in matrices.items()})

    def score(metric, route, method, rows, err):
        valid = np.isfinite(err).all(axis=1)
        loss_rows.extend((held, index, metric, route, method, c, float(v))
                         for c, v in zip(donors[rows[valid]], np.mean(err[valid]**2, axis=1)))

    for key in (k for k in f.files if k.endswith("_test") and "__" not in k):
        route = key[:-5]
        a = route.split("to")[1]
        rows = np.array([idpos[s] for s in f[key][:, 0]], dtype=int)
        end, change = f[route + "_truth"], f[route + "_actual_change"]
        predictions = {}
        for label, q in projections.items():
            kernel, shift, _, _ = transitions[label, a]
            for budget, state in (("0", prior), ("AB", updated), ("swap", swapped)):
                cut = state[rows] @ q
                step = cut @ kernel + shift
                y, dy = center + step @ q.T @ D.T, (step - cut) @ q.T @ D.T
                name = label + "_" + budget
                predictions[name] = y, dy
                if label == "full7" and budget != "swap":
                    for kind, realized in (("endpoint", y), ("change", dy)):
                        np.testing.assert_allclose(f[f"{route}_branch_{budget}_{kind}"], realized, atol=1e-11, rtol=0)
                if budget in ("0", "AB") and label not in ("mean3", "full7"):
                    train_prefix = f["test_first"][rows]
                    blocks = design(train_prefix, np.full(len(rows), a), cut, levels, False)
                    predictions[label + "_direct_" + budget] = np.hsplit(controls[label, budget](blocks), 2)
                    if budget == "AB":
                        start = cut @ q.T
                        final = start * f[f"branch_{a}_rho"] + f[f"branch_{a}_shift"]
                        predictions[label + "_full_transition_" + budget] = center + final @ D.T, (final - start) @ D.T
        for budget in ("0", "AB"):
            predictions["direct_raw_" + budget] = tuple(f[f"{route}_direct_{budget}_{kind}"]
                                                       for kind in ("endpoint", "change"))
        tests[route] = (dict(zip(f[key][:, 0], range(len(rows)))), predictions)
        for method, (y, dy) in predictions.items():
            archive[f"{route}_{method}_end"] = y
            archive[f"{route}_{method}_change"] = dy
            if held in ("seen", route):
                score("endpoint", route, method, rows, y - end)
                score("change", route, method, rows, dy - change)

    for key in (k for k in f.files if k.endswith("_test") and "__" in k):
        pair = key[:-5]
        a, b = pair.split("__")
        sources = f[key][:, 0]
        rows = np.array([idpos[s] for s in sources], dtype=int)
        left, right = (tests[m][0] for m in (a, b))
        lia, lib = [[pos[s] for s in sources] for pos in (left, right)]
        ga, gb = (tests[m][1] for m in (a, b))
        truth = f[pair + "_truth"]
        predicted = {m: ga[m][0][lia] - gb[m][0][lib] for m in ga}
        predicted["zero"] = np.zeros_like(truth)
        for method, value in predicted.items():
            archive[f"{pair}_{method}_branch"] = value
            score("branch", pair, method, rows, value - truth)
            for i, j in combinations(range(len(rows)), 2):
                residual = (value[i] - value[j]) - (truth[i] - truth[j])
                score("clone_by_branch", pair, method, rows[[i, j]], np.repeat(residual[None, :], 2, axis=0))
        for label in projections:
            ok = present[rows]
            for method in (label + "_AB", label + "_swap"):
                error = predicted[method][ok] - truth[ok]
                score("matched_branch", pair, method, rows[ok], error)
    return dict(supported_pairs=known_pairs, closure=attention), archive


def run(args):
    raw = sparse.load_npz(args.counts).tocsr().astype(float)
    counts = (sparse.diags(1e4 / np.asarray(raw.sum(1)).ravel()) @ raw).tocsr()
    counts.data = np.log1p(counts.data)
    decl = json.loads((args.strict / "summary.json").read_text(encoding="utf-8"))
    records, diagnostics = [], {}
    for file in sorted(args.strict.glob("*/fold_*.npz")):
        held = file.parent.name
        assert held != ""
        with np.load(file, allow_pickle=False) as f:
            assert str(f["held_route"]) == held and held not in f["train_route"]
            d, a = open_fold(f, counts, held, int(file.stem.split("_")[1]), records)
        diagnostics[f"{held}/{file.stem}"] = d
        dest = args.out / held
        dest.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(dest / file.name, **a)
    assert len(diagnostics) == 45
    losses = pd.DataFrame(records, columns=["held", "fold", "metric", "route", "method", "clone", "mse"])
    scores = {"seen": metrics(losses[losses.held == "seen"]),
              "held_route": metrics(losses[losses.held != "seen"])}
    for role, role_old in (("seen", "seen"), ("held_route", "globally_held_route")):
        for name in ("endpoint", "change", "branch", "clone_by_branch"):
            for n, p in (("full7_0", "branch_0"), ("full7_AB", "branch_AB"),
                         ("direct_raw_AB", "direct_AB")):
                x = scores[role][name][n]["equal_clone_rmse"]
                y = decl[role_old][name][p]["equal_clone_rmse"]
                np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
    losses.to_csv(args.out / "losses.csv", index=False)
    result = dict(held_scope="one mother culture, held clones and routes", folds=diagnostics, scores=scores)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("strict", "counts", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
