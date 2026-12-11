"""Check whether a measured early donor state provides useful later RNA information."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from joint_encoder import DIM, attenuation, balance, train_model


def trajectories(path):
    with np.load(path, allow_pickle=False) as data:
        counts = data["counts"].astype(float)
        genes = data["gene_id"]
        keys = list(zip(*(data[k].tolist() for k in ("culture_batch", "donor", "cell_type", "history", "hours"))))
        samples = data["sample"].copy()
    assert counts.shape[0] == len(set(samples)) == 94
    assert counts.shape[1] == len(set(genes))
    assert np.min(counts) >= 0 and np.min(counts.sum(1)) > 0
    library = np.log1p(1e6 * counts / counts.sum(1, keepdims=True))
    grouped = defaultdict(list)
    for key, row in zip(keys, library):
        grouped[key].append(row)
    measured = {k: np.mean(v, axis=0) for k, v in grouped.items()}
    repeats = [{"batch": k[0], "cell_type": k[2], "action": k[3], "hours": k[4], "libraries": len(v)}
               for k, v in grouped.items() if len(v) > 1]
    rows, before, after = [], [], []
    for batch, donor, cell, action, time in sorted(measured):
        prefix = (batch, donor, cell)
        second, control_early, control_late = (prefix + (a, t) for a, t in [
            (action, 120), ("Th0", 16), ("Th0", 120)])
        if (time != 16 or action in ("Th0", "Resting") or
                any(k not in measured for k in (second, control_early, control_late))):
            continue
        rows.append((batch, donor, cell, action))
        before.append(measured[prefix + (action, 16)] - measured[control_early])
        after.append(measured[second] - measured[control_late])
    batch, donor, cell, action = np.array(rows).T
    assert len(np.unique(batch)) == 2
    assert sum(len(set(donor[batch == b])) for b in set(batch)) == len(set(donor))
    return genes, batch, donor, cell, action, np.stack(before), np.stack(after), repeats


def ridge(features, y, weights):
    gram = (features.T * weights) @ features
    alpha = 0.1 * np.trace(gram) / gram.shape[0]
    return np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), (features.T * weights) @ y)


def fit_fold(held, genes, batch, donor, cell, action, before, after):
    fit = batch != held
    labels = list(zip(cell, action))
    support = {a for a in set(labels) if len(set(donor[fit & np.array([k == a for k in labels])])) >= 2}
    all_held = batch == held
    supported = np.array([k in support for k in labels])
    fit &= supported
    test = all_held & supported
    coverage = []
    for cell_type, condition in sorted(set(labels)):
        matching = (cell == cell_type) & (action == condition)
        coverage.append(dict(cell_type=cell_type, action=condition,
                             train_donors=len(set(donor[matching & ~all_held])),
                             test_donors=len(set(donor[matching & all_held])),
                             eligible=bool(np.any(matching & test))))
    receipt = dict(training_windows=int(fit.sum()), held_windows=int(all_held.sum()),
                   test_windows=int(test.sum()), coverage=coverage)
    if not test.any():
        receipt.update(status="no_shared_cell_type_and_action", scores=None)
        return receipt, None
    mean = []
    for a in (before, after):
        ref = {tag: np.mean(a[fit & np.array([k == tag for k in labels])], axis=0) for tag in support}
        mean.append(np.stack([ref.get(k, np.zeros(len(genes))) for k in labels]))
    pre, post = before - mean[0], after - mean[1]
    weighted = balance(batch[fit], donor[fit])
    mask = np.array([hashlib.sha256(g.encode()).digest()[0] % 2 == 0 for g in genes])
    size = weighted @ (pre[fit]**2 + post[fit]**2)
    order = np.argsort(-size, kind="stable")
    inputs = order[mask[order]][:192]
    targets = order[~mask[order]][:128]
    assert not np.intersect1d(inputs, targets).size
    x = pre[:, inputs]
    x = x / np.maximum(np.sqrt(weighted @ (x[fit]**2)), 0.05)
    y0, y1 = pre[:, targets], post[:, targets]
    delta = y1 - y0
    cut = np.flatnonzero(test)
    same_action = [cut[(cell[cut] == cell[k]) & (action[cut] == action[k]) & (donor[cut] != donor[k])] for k in cut]
    scores, saved = {}, dict(cut=cut, input_genes=genes[inputs], score_genes=genes[targets],
                             true_endpoint=y1[cut], true_change=delta[cut],
                             reference_early=mean[0][cut][:, targets], reference_late=mean[1][cut][:, targets])
    weight = balance(batch[cut], donor[cut])

    def evaluate(name, value, change):
        end_mse = np.mean((value[cut] - y1[cut])**2, axis=1)
        change_mse = np.mean((change[cut] - delta[cut])**2, axis=1)
        swap = np.array([np.mean((change[alt] - delta[k])**2) if len(alt) else np.nan
                         for k, alt in zip(cut, same_action)])
        matched = np.isfinite(swap)
        w_match = balance(batch[cut[matched]], donor[cut[matched]])
        rmse = lambda v, w: float(np.sqrt(w @ v))
        scores[name] = dict(endpoint=rmse(end_mse, weight), change=rmse(change_mse, weight),
                            swap_windows=int(matched.sum()),
                            matched_own_change=rmse(change_mse[matched], w_match) if matched.any() else None,
                            matched_swap_change=rmse(swap[matched], w_match) if matched.any() else None)
        saved.update({f"{name}_endpoint": value[cut], f"{name}_change": change[cut],
                      f"{name}_change_mse": change_mse, f"{name}_swap_mse": swap})

    evaluate("common_action_stage", np.zeros_like(y1), np.zeros_like(delta))
    all_target = np.column_stack((y1, delta))
    n = len(weighted)
    lag = np.full(n, 104 / 24.)
    data = (np.tile(x[fit], (2, 1)), np.r_[y0[fit], y1[fit]], np.r_[np.zeros(n), lag],
            np.zeros(2*n), np.tile(weighted, 2) * 0.5)
    pca = np.linalg.svd(x[fit] * np.sqrt(weighted[:, None]), full_matrices=False)[2][:DIM].T
    cross = (x[fit].T * weighted) @ np.column_stack((y0[fit], delta[fit]))
    pred = np.linalg.svd(cross, full_matrices=False)[0][:, :DIM]
    for name, q in (("pca", pca), ("predictive", pred)):
        _, rate, reader, _ = train_model(q, data, np.zeros((len(inputs), len(inputs))), "frozen", "flow")
        z = x @ q
        decay, _ = attenuation(np.full(len(z), 104 / 24.), np.zeros(len(z)), rate, "flow")
        evaluate("flow_" + name, (z * decay) @ reader, (z * (decay - 1)) @ reader)
        e, d = np.split(z @ ridge(z[fit], all_target[fit], weighted), 2, axis=1)
        evaluate("direct_" + name, e, d)
        saved.update({name + "_encoder": q, name + "_rate": rate, name + "_flow_reader": reader})
    full_reader = ridge(x[fit], all_target[fit], weighted)
    e, d = np.split(x @ full_reader, 2, axis=1)
    evaluate("direct_full", e, d)
    saved.update(full_reader=full_reader, test_row_batch=batch[cut], test_row_donor=donor[cut],
                 test_row_cell=cell[cut], test_row_action=action[cut])
    receipt.update(status="scored", scores=scores)
    return receipt, saved


def run(args):
    genes, batch, donor, cell, action, before, after, repeats = trajectories(args.bulk)
    summary = dict(data_sha256=hashlib.sha256(args.bulk.read_bytes()).hexdigest(),
                   matched_windows=len(batch), donor_count=len(set(donor)), repeats=repeats, batches={})
    for held in np.unique(batch):
        score, output = fit_fold(held, genes, batch, donor, cell, action, before, after)
        summary["batches"][held] = score
        if output is not None:
            np.savez_compressed(args.out / ("held_" + held + ".npz"), **output)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bulk", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args)
