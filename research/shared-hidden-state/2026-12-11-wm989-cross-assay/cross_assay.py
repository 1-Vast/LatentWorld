"""Test discarded RNA marker directions against held WM989 gDNA branches."""

import argparse
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

from barcode_state import ACTIONS, inputs
from strict_flow import model
from verify_wm import hashfile, raw_tables, ridge


ALPHAS = np.array([.001, .01, .1, 1., 10.])
PORT = tuple(combinations(range(3), 2))


def keys(table):
    return table["clones"].astype(str), np.array([ACTIONS[p].lower() for p in table["prefixes"]])


def digest(value):
    return sha256(value.encode()).digest()


def main_folds(rna, table):
    _, clone, _, split, *_ = rna
    previous = dict(zip(clone, split))
    out = np.array([previous.get(c, int.from_bytes(digest(c), "big") % 5) for c in table["clones"]])
    return out, set(previous)


def encode(raw, prefixes, f):
    index = {name: i for i, name in enumerate(f["prefix_names"])}
    pooled = f["prefix_means"].mean(axis=0)
    p = np.stack([f["prefix_means"][index[n]] if n in index else pooled for n in prefixes])
    a = raw[:, ::2] - p[:, :16:2]
    b = raw[:, 1::2] - p[:, 1:16:2]
    predicted = (p[:, 16:]-f["readout_mean"]) @ f["branch_decoder"]
    return predicted + ridge(f, "branch_A", a) + ridge(f, "branch_B", b-ridge(f, "B_given_A", a))


def marker_index(f, gene_map):
    a, b = f["panel_A"], f["panel_B"]
    return [gene_map[n] for n in np.column_stack((a, b)).ravel()]


def reconcile(cut_x, labels, clones, fmap, source):
    found, error = 0, 0.
    idx = {(p, c): i for i, (p, c) in enumerate(zip(labels, clones))}
    for k in range(5):
        with np.load(source/"seen"/f"fold_{k}.npz", allow_pickle=False) as f:
            hit = [(i, idx[p, c]) for i, (p, c) in enumerate(zip(f["test_first"], f["test_clone"]))
                   if (p, c) in idx]
            if not hit:
                continue
            old, full = np.array(hit).T
            design = cut_x[full][:, marker_index(f, fmap)]
            z = encode(design, labels[full], f)
            err = abs(z-f["branch_AB_cut"][old]).max()
            error = max(error, float(err))
            found += len(hit)
    assert found >= 60 and error < 2e-8, (found, error)
    return {"overlap_groups": found, "max_abs_state_error": error}


def terminal_holdout(rna, target, fold, result):
    lib, clone, genes, split, source, edges, triplets, counts = rna
    target = target.lower()
    starts = sorted(set(lib[source])-{target})
    keys = set(zip(lib, clone))
    permitted = set()
    for pre in starts:
        endpoints = [r for r in edges if r.split("to")[0] == pre]
        permitted.update(c for c in clone[lib == pre]
                         if sum((r, c) in keys for r in endpoints) >= 2)
    retained = np.isin(clone, sorted(permitted))
    source = source[retained[source] & np.isin(lib[source], starts)]
    allowed = {k: v[retained[v[:, 0]]] for k, v in edges.items() if k.split("to")[0] in starts}
    assert len(allowed) < len(edges) and retained.any()
    pairs = {k: v[retained[v[:, 0]]] for k, v in triplets.items() if set(k.split("__")) <= set(allowed)}
    result.mkdir(parents=True, exist_ok=True)
    model(fold, "__excluded_prefix__", (lib, clone, genes, split, source, allowed, pairs, counts), result, [])
    file = result/f"fold_{fold}.npz"
    with np.load(file, allow_pickle=False) as f:
        assert all(r.split("to")[0] != target for r in f["train_route"])
        assert (split[f["train_source"]] != fold).all() and (split[f["train_target_rows"]] != fold).all()
        assert not any(lib[f["train_source"]] == target) and target not in f["prefix_names"]
        assert retained[f["train_source"]].all()
    return file


def observations(data, pooled_path, primary_path):
    with np.load(pooled_path, allow_pickle=False) as pooled, np.load(primary_path, allow_pickle=False) as primary:
        np.testing.assert_array_equal(pooled["labels"], primary["labels"])
        index = {c: i for i, c in enumerate(pooled["genes"])}
        names = {s: i for i, s in enumerate(pooled["labels"])}
        total = pooled["reads"]
        first = np.zeros_like(total)
        first[:, [index[c] for c in primary["genes"]]] = primary["reads"]
    remain = total-first
    assert (remain >= 0).all()
    counts = np.full_like(data["targets"], np.nan, dtype=float)
    split_a, split_b, pooled_log, pooled_pc5 = (counts.copy() for _ in range(4))
    first_sample = total[names["FirstSample"]]
    cols = [index[c] for c in data["clones"]]
    data["start"] = np.log(first_sample[cols]+.5)-np.log(first_sample.sum())
    for p, label in enumerate(ACTIONS):
        own = data["prefixes"] == p
        first_action = total[names[label]]
        own_cols = np.asarray(cols)[own]
        data["cut"][own] = np.log(first_action[own_cols]+.5)-np.log(first_action.sum())
    for p, a in product(range(3), repeat=2):
        if p == a == 2:
            continue
        present = data["prefixes"] == p
        row = names[ACTIONS[p]+"to"+ACTIONS[a]]
        cols = [index[c] for c in data["clones"][present]]
        np.testing.assert_array_equal(total[row, cols], data["targets"][present, a])
        pooled_log[present, a] = np.log(total[row, cols]+.5)-np.log(total[row].sum())
        pooled_pc5[present, a] = np.log(total[row, cols]+5.)-np.log(total[row].sum())
        n_a, n_b = first[row].sum(), remain[row].sum()
        if min(n_a, n_b) <= 0:
            continue
        for two, view, depth in ((split_a, first, n_a), (split_b, remain, n_b)):
            two[present, a] = np.log(view[row, cols]*(min(n_a, n_b)/depth)+.5)
    return {"pooled": pooled_log, "primary": split_a, "remainder": split_b, "pooled_pc5": pooled_pc5}


def within(x, groups):
    x = x.copy()
    for v in np.unique(groups):
        selected = groups == v
        x[selected] -= x[selected].mean(axis=0)
    return x


def ridge_path(x, y, prefixes):
    z, target = within(x, prefixes), within(y, prefixes)
    _, group, n = np.unique(prefixes, return_inverse=True, return_counts=True)
    w = 1./(len(n)*n[group])
    scale = np.sqrt(w @ z**2)
    scale = np.where(scale > 1e-12, scale, 1.)
    u, s, vt = np.linalg.svd(z/scale*np.sqrt(w[:, None]), full_matrices=False)
    proj = u.T @ (target*np.sqrt(w))
    return (vt.T @ ((s[None, :] / (ALPHAS[:, None] + s[None, :]**2) * proj).T))/scale[:, None]


def select(x, y, prefix, fold, train):
    errors = []
    for h in np.unique(fold[train]):
        use = train & (fold != h)
        val = train & (fold == h)
        b = ridge_path(x[use], y[use], prefix[use])
        delta = within(x[val] @ b-y[val, None], prefix[val])
        errors.append(np.mean(delta**2, axis=0))
    pick = np.argmin(np.mean(errors, axis=0))
    return ridge_path(x[train], y[train], prefix[train])[:, pick], float(ALPHAS[pick])


def matching(cut, depth, ids):
    if len(ids) <= 1:
        return np.arange(len(ids))
    order = np.lexsort((ids, depth, cut))
    out = np.empty(len(ids), dtype=int)
    pair_limit = len(ids) - 3 if len(ids) % 2 else len(ids)
    out[order[:pair_limit]] = order[:pair_limit].reshape(-1, 2)[:, ::-1].ravel()
    if pair_limit < len(ids):
        out[order[pair_limit:]] = np.roll(order[pair_limit:], 1)
    assert (out != np.arange(len(ids))).all()
    return out


def joint_matching(features, train, test):
    scales = np.maximum(features[train].std(axis=0), 1e-12)
    x = features[test]/scales
    cost = np.sum((x[:, None, :]-x[None, :, :])**2, axis=-1)
    np.fill_diagonal(cost, np.inf)
    i, j = linear_sum_assignment(cost)
    assert (i == np.arange(len(i))).all() and (i != j).all()
    return j


def nested_correction(base, extra, y, prefix, fold, train, base_coef, alpha):
    base_index = np.flatnonzero(ALPHAS == alpha).item()
    errors = []
    for h in np.unique(fold[train]):
        inner = train & (fold != h)
        held = train & (fold == h)
        beta = ridge_path(base[inner], y[inner], prefix[inner])[:, base_index]
        path = ridge_path(extra[inner], y[inner]-base[inner]@beta, prefix[inner])
        v = base[held] @ beta
        candidate = np.column_stack((v, v[:, None]+extra[held] @ path))
        errors.append(np.mean(within(candidate-y[held, None], prefix[held])**2, axis=0))
    chosen = int(np.argmin(np.mean(errors, axis=0)))
    if chosen == 0:
        return np.zeros(extra.shape[1]), 0.
    path = ridge_path(extra[train], y[train]-base[train]@base_coef, prefix[train])
    return path[:, chosen-1], float(ALPHAS[chosen-1])


def state_for_fold(x, labels, gene_map, frozen):
    markers = marker_index(frozen, gene_map)
    raw = x[:, markers]
    state = encode(raw, labels, frozen)
    # The encoder is affine, with the same slope under each known prefix.
    anchor = np.repeat(labels[:1], 17)
    rows = encode(np.vstack((np.zeros((1, 16)), np.eye(16))), anchor, frozen)
    e = rows[1:]-rows[0]
    u, s, _ = np.linalg.svd(e, full_matrices=True)
    assert (s > 1e-9).all()
    n = u[:, 7:]
    np.testing.assert_allclose(n.T@e, 0., atol=1e-12)
    np.testing.assert_allclose(encode(raw+n[:, 0], labels, frozen), state, atol=1e-12)
    residues = raw@n
    return state, residues, raw, np.array(markers), s


def score_predictions(preds, obs, prefix_name, fold, pair, same_readout):
    result = {}
    for name, goal in obs.items():
        if not np.isfinite(goal).all():
            continue
        by = {}
        centered = goal - goal.mean()
        for m, v in preds.items():
            d = v-v.mean()-centered
            by[m] = float(np.mean(d*d))
        result[name] = dict(prefix=prefix_name, fold=fold, pair=pair, n=len(goal), mse=by,
                            rna_protected_scope=same_readout)
    return result


def fold_predictions(table, x, folds, goals, scope, p, fold, frozen, gene_map, out):
    clones, prefixes = keys(table)
    base = np.c_[table["start"], table["cut"], np.log1p(table["depths"].sum(1))]
    state, null, raw, markers, s = state_for_fold(x, prefixes, gene_map, frozen)
    results = []
    for a, b in PORT:
        y = goals["pooled"][:, a]-goals["pooled"][:, b]
        train = (folds != fold) & np.isfinite(y)
        if scope == "held_prefix":
            train &= table["prefixes"] != p
        test = (folds == fold) & (table["prefixes"] == p) & np.isfinite(y)
        if not test.any():
            continue
        assert test.sum() > 3 and train.sum() > 20
        assert not set(clones[train])&set(clones[test])
        g = np.var(x[train], axis=0)
        g[markers] = -1.
        wider = np.argsort(-g, kind="stable")[:112]
        ends = []
        for arm in (a, b):
            name = ACTIONS[arm].lower()
            ends.append(state*frozen["branch_"+name+"_rho"] + frozen["branch_"+name+"_shift"])
        designs = {"gdna": base, "state": np.c_[base, state],
                   "flow": np.c_[base, ends[0]-ends[1]], "state_plus_null": np.c_[base, state, null],
                   "raw16": np.c_[base, raw], "raw128": np.c_[base, raw, x[:, wider]]}
        preds = {"zero": np.zeros(test.sum())}
        coefficients, penalties, inputs = {}, {}, {}
        for name, features in designs.items():
            beta, alpha = select(features, y, prefixes, folds, train)
            inputs[name], coefficients[name], penalties[name] = features[test], beta, alpha
            preds[name] = features[test] @ beta
        swap = matching(table["cut"][test], base[test, 2], clones[test])
        swap_design = np.c_[base[test], state[test], null[test][swap]]
        preds["swapped_null"] = swap_design @ coefficients["state_plus_null"]
        joint_swap = joint_matching(designs["state"], train, test)
        joint_design = np.c_[base[test], state[test], null[test][joint_swap]]
        preds["joint_swapped_null"] = joint_design @ coefficients["state_plus_null"]
        correction, correction_alpha = nested_correction(designs["state"], null, y, prefixes, folds, train,
                                                          coefficients["state"], penalties["state"])
        preds["fixed_state_plus_null"] = preds["state"] + null[test] @ correction
        preds["fixed_state_swapped_null"] = preds["state"] + null[test][joint_swap] @ correction
        # Verify that changing held outcomes cannot change coefficients (all fitted inputs are fixed).
        mutated_y = y.copy()
        mutated_y[test] = np.arange(test.sum())*55.-17.
        beta, _ = select(designs["state_plus_null"], mutated_y, prefixes, folds, train)
        np.testing.assert_array_equal(beta, coefficients["state_plus_null"])
        pair = f"{ACTIONS[a]}__{ACTIONS[b]}"
        obs = {n: (v[test, a]-v[test, b]) for n, v in goals.items()}
        scores = score_predictions(preds, obs, ACTIONS[p], fold, pair, scope)
        results.append(scores)
        obj = {**{"pred_"+k: v for k, v in preds.items()}, **{"truth_"+k: v for k, v in obs.items()},
               **{"coef_"+k: v for k, v in coefficients.items()}, **{"input_"+k: v for k, v in inputs.items()}}
        np.savez_compressed(out/f"{scope}_{p}_{fold}_{a}_{b}.npz", **obj,
                            penalty_names=np.array(list(penalties)), penalties=np.array(list(penalties.values())),
                            train_clones=clones[train], train_prefixes=prefixes[train], clones=clones[test],
                            state=state[test], end_a=ends[0][test],
                            end_b=ends[1][test], swappable=swap, null=null[test], swap_design=swap_design,
                            joint_swap=joint_swap, joint_design=joint_design, correction=correction,
                            correction_alpha=correction_alpha,
                            singular_values=s, marker_index=markers, wide_selected=wider)
    return results


def summary(folds):
    out = {}
    for mode in ("held_clone", "held_prefix"):
        for part in ("pooled", "primary", "remainder", "pooled_pc5"):
            cells = {}
            for fold in folds:
                if part in fold and fold[part]["rna_protected_scope"] == mode:
                    val = fold[part]
                    key = (val["prefix"], val["pair"])
                    cells.setdefault(key, []).append(val)
            assert cells
            reduced = {}
            for key, rows in cells.items():
                weight = np.array([row["n"] for row in rows])
                reduced[key] = {n: float(weight @ [row["mse"][n] for row in rows]/weight.sum())
                                for n in rows[0]["mse"]}
            for sub in ("all", *ACTIONS):
                selected = {k: v for k, v in reduced.items() if sub in ("all", k[0])}
                if selected:
                    out[f"{mode}/{part}/{sub}"] = {
                        "totals": {m: float(np.sqrt(np.mean([v[m] for v in selected.values()])))
                                   for m in next(iter(selected.values()))},
                        "by_pair": {"/".join(k): {m: float(np.sqrt(r)) for m, r in v.items()}
                                    for k, v in selected.items()}}
    return out


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("frozen", "folds"):
        (args.out/name).mkdir(exist_ok=True)
    audit = json.loads((args.run/"summary.json").read_text(encoding="utf-8"))["sha256"]
    assert all(hashfile(getattr(args, key)) == val for key, val in audit.items())
    table = inputs(args.cut, args.pooled)
    rna = raw_tables(SimpleNamespace(**vars(args)))
    x = table["counts"].sum(axis=1)
    x = np.log1p(10000.*x/x.sum(axis=1, keepdims=True))
    clones, prefixes = keys(table)
    gene_map = {n: i for i, n in enumerate(table["genes"])}
    old = reconcile(x, prefixes, clones, gene_map, args.strict)
    folds, previous = main_folds(rna, table)
    targets = observations(table, args.pooled, args.primary)
    rolls = []
    for p, k in product(range(3), range(5)):
        frozen_path = terminal_holdout(rna, ACTIONS[p], k, args.out/"frozen"/ACTIONS[p])
        with np.load(frozen_path, allow_pickle=False) as f:
            for scope in ("held_clone", "held_prefix"):
                rolls.extend(fold_predictions(table, x, folds, targets, scope, p, k, f, gene_map, args.out/"folds"))
    counts = table["targets"]
    source_hashes = {name: hashfile(getattr(args, name)) for name in ("pooled", "primary")}
    source_hashes.update({name: hashfile(args.cut/name) for name in ("genes.txt", "groups.tsv", "umi.i32")})
    result = dict(old_state_replayed=old, input_hashes=source_hashes, RNA_original_sources=audit,
                  states=len(clones), clones=len(set(clones)), previously_unseen_clones=len(set(clones)-previous),
                  arm_counts=int((counts >= 0).sum()), observed_zeros=int((counts == 0).sum()),
                  scores=summary(rolls), folds=rolls)
    (args.out/"scores.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("groups", "counts", "genes", "routes", "run", "strict", "cut", "pooled", "primary", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
