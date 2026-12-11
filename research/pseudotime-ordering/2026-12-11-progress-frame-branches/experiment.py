"""Evaluate frame transport on public LARRY and CHLA-9 archive panels."""

from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from choice import PAIR, archive_panel, score_methods
from frames import run_fold


def larry(panel):
    with np.load(panel, allow_pickle=False) as f:
        source, clone, phase, fate, genes = (f[k] for k in ("x", "clone", "phase", "fate", "gene"))
    marker = np.argsort([sha256(g.encode()).hexdigest() for g in genes])
    use, read = marker[:46], marker[46:]
    phases = ((0, 1, 2), (0, 3, 4))
    groups = {(c, t): np.flatnonzero((clone == c) & (phase == t))
              for c in np.unique(clone[phase == 0]) for t in range(5)}
    ids = sorted(c for c, t in groups if t == 0 and len(groups[c, 2]) and len(groups[c, 4]))
    assert len(ids) == 44
    ids = np.array(sorted(ids, key=lambda c: sha256(f"larry-v1-{c}".encode()).digest()))
    raw = np.full((len(ids), 2, 3, len(use)), np.nan)
    y = np.zeros((len(ids), 2, len(read) + 5))
    for i, c in enumerate(ids):
        for a, route in enumerate(phases):
            for t, sample in enumerate(route):
                rows = groups[c, sample]
                if len(rows):
                    raw[i, a, t] = source[rows][:, use].mean(0)
            rows = groups[c, route[-1]]
            y[i, a] = np.r_[source[rows][:, read].mean(0), np.bincount(fate[rows], minlength=5) / len(rows)]
    return ids, raw, y, np.array_split(np.arange(len(ids)), 5), len(read)


def chla(panel):
    d, pair_reps, stable, winners, info = archive_panel(panel)
    ids = np.arange(1, 8)
    lookup = {name: i for i, name in enumerate(d["samples"])}
    row = np.array([[lookup.get(f"{t}.{i}", -1) for t in ("vdc2", "ec2", "vdc3")] for i in ids])
    z = d["static_z"][row].astype(float)
    raw = d["rna"][row][..., d["observed"]].astype(float)
    z[row < 0] = np.nan
    raw[row < 0] = np.nan
    ordering = np.argsort(d["lineage"][d["phase"] == 4])
    response = d["replicates"][d["phase"] == 4][ordering].mean(-1)
    pair_ids = [np.flatnonzero(d["action_id"] == name).item() for name in PAIR]
    return ids, raw[:, None], z[:, None], response[:, None], pair_ids, pair_reps, stable, winners, info


def simplex(a):
    ordered = np.sort(a, axis=-1)[..., ::-1]
    n = np.arange(1, a.shape[-1] + 1)
    running = (ordered.cumsum(-1) - 1.0) / n
    idx = (ordered > running).sum(-1, keepdims=True) - 1
    return np.maximum(a - np.take_along_axis(running, idx, axis=-1), 0.0)


def larry_metrics(values, true, n):
    result = {}
    for name, pred in values.items():
        er = pred[..., :n] - true[..., :n]
        fate = simplex(pred[..., n:])
        delta = (fate - true[..., n:])[:, 1] - (fate - true[..., n:])[:, 0]
        result[name] = {
            "rna_endpoint": float(np.sqrt(np.mean(er**2))),
            "rna_branch": float(np.sqrt(np.mean((er[:, 1] - er[:, 0])**2))),
            "fate_branch": float(np.sqrt(np.mean(delta**2))),
            "fate_branch_centered": float(np.sqrt(np.mean((delta - delta.mean(0))**2))),
        }
    return result


def chla_metrics(p, ht, truth, ids, pair, reps, support, winners):
    p = {k: v[..., 0, :] for k, v in p.items()}
    difference = lambda a: a[..., pair[1]] - a[..., pair[0]]
    scores = {"common": difference(p["zero_state"]), **{k: difference(v) for k, v in p.items()}}
    seen = np.unique(ht)
    result, coverage = score_methods(scores, np.searchsorted(seen, ht), difference(truth[seen, 0]),
                                     support[seen], winners[seen], reps[seen], ids[seen])
    Y = truth[ht, 0]
    compare = lambda v: v[:, 0] - v[:, 1]
    for key, pred in p.items():
        error = compare(Y - pred)
        error -= error.mean(-1, keepdims=True)
        method = result[key]
        method["all_drug_double_difference"] = float(np.sqrt(2 / (1 - 1 / error.shape[-1]) * np.mean(error**2)))
        method["pairwise_delta_rmse"] = float(np.sqrt(np.mean((compare(scores[key]) - compare(difference(Y)))**2)))
    return result, coverage


def pct(x):
    return float(np.sqrt(np.mean(x**2)))


def run(larry_path, chla_path, out):
    out.mkdir(exist_ok=True, parents=True)
    ids, raw, truth, folds, n = larry(larry_path)
    predictions = {}
    for k, held in enumerate(folds):
        train = np.setdiff1d(np.arange(len(ids)), held)
        x = raw[train, 0, 0]
        center = x.mean(0)
        scale = np.maximum(x.std(0), 0.1)
        basis = np.linalg.svd((x - center) / scale, full_matrices=False)[2][:8].T
        states = ((raw - center) / scale) @ basis
        p, saved = run_fold(states, raw, truth, train, held)
        np.savez_compressed(out / f"larry_{k:02}.npz", **saved, **{"prediction_" + m: v for m, v in p.items()},
                            held=ids[held], observed_truth=truth[held])
        for m, v in p.items():
            predictions.setdefault(m, []).append(v)
    p = {k: np.concatenate(v) for k, v in predictions.items()}
    open_scores = larry_metrics({k: v for k, v in p.items() if np.isfinite(v).all()}, truth, n)
    has_cut = np.isfinite(raw[:, :, 1]).all(axis=(1, 2))
    updated = {k: v[has_cut] for k, v in p.items() if np.isfinite(v[has_cut]).all()}
    valid_swap = has_cut.copy()
    for t in folds:
        if has_cut[t].sum() < 2:
            valid_swap[t] = False
    updates_swapped = larry_metrics({k: p[k][valid_swap] for k in
                                    ("line", "line_update_full", "line_update_swap", "line_update_swap_axis",
                                     "line_update_swap_normal", "direct_raw_updated")},
                                   truth[valid_swap], n)
    zero = pct(truth[:, 1, n:] - truth[:, 0, n:])
    report = {"larry": dict(clones=len(ids), true_cut_clones=int(has_cut.sum()), swap_clones=int(valid_swap.sum()),
                            open=open_scores, observed=larry_metrics(updated, truth[has_cut], n),
                            observed_swap=updates_swapped, zero_fate_difference=zero)}
    ids, raw, state, y, pair, reps, support, winners, info = chla(chla_path)
    p = {}
    held = np.array(list(combinations(range(len(ids)), 2)))
    for k, pair_held in enumerate(held):
        train = np.setdiff1d(np.arange(len(ids)), pair_held)
        values, saved = run_fold(state, raw, y, train, pair_held)
        # Check that terminal additive updates retain the same frozen decoder for both components.
        np.testing.assert_allclose(values["observed_final"],
                                   values["one_update_axis"] + values["one_update_normal"] - values["line_one"],
                                   atol=1e-12)
        np.savez_compressed(out / f"chla_{k:02}.npz", **saved,
                            **{"prediction_" + m: v for m, v in values.items()},
                            held=ids[pair_held], observed_truth=y[pair_held], pair_ids=pair,
                            technical_margin=reps[pair_held])
        for m, v in values.items():
            p.setdefault(m, []).append(v)
    p = {k: np.array(v) for k, v in p.items()}
    source = [k for k in p if np.isfinite(p[k]).all()]
    has_start = np.isfinite(state[:, :, 0]).all(axis=(1, 2))
    early = has_start[held].all(1)
    from_cut, cut_support = chla_metrics({k: p[k] for k in source}, held, y, ids, pair, reps, support, winners)
    early_open, early_support = chla_metrics({k: p[k][early] for k in p if np.isfinite(p[k][early]).all()},
                                             held[early], y, ids, pair, reps, support, winners)
    report["chla"] = dict(source=info, from_ec2=from_cut, from_vdc2=early_open,
                          cut_support=cut_support, early_support=early_support)
    (out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(*(Path(x) for x in sys.argv[1:]))
