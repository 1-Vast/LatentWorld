"""Verify all exported windows against the study source panels and archived Cuomo models."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


PINNED = {
    "cuomo": "cef69bed971dc6175a44575d33137cea9e8324fd2c70415899a06bee9ddc7b3e",
    "tcell": "038695d51c5366cd6058dbd750dc0c5217fd2e18a17183449a066a53b39952ad",
    "sleep": "67d0eb7e836735523858fd4aa649202e2f0119366bb40623b0eb84ad3a1168a2",
    "rat": "bf3031b49bccce762546a3c5686705e982b3785b84737b31acb6531e3097b518",
}


def hash_order(values, prefix):
    return sorted(values, key=lambda v: sha256((prefix + str(v)).encode()).hexdigest())


def partition(study, groups, fold):
    unique = set(groups)
    outer = hash_order(unique, f"outer/{study}/")
    test = {g for pos, g in enumerate(outer) if pos % 3 == fold}
    other = hash_order(unique - test, f"development/{study}{fold}/")
    dev = set(other[:max(1, round(len(other) / 4))])
    return np.array(["test" if g in test else "dev" if g in dev else "train" for g in groups])


def feature_indices(x, genes, role, method):
    training = x[role == "train"].astype(np.float64)
    mean = training.mean(axis=(0,1))
    keep = np.flatnonzero((mean >= np.median(mean)) & (training.var(axis=(0,1)) > 1e-9))
    if method == "hash":
        rank = sorted(keep, key=lambda i: sha256(str(genes[i]).encode()).hexdigest())
    else:
        temporal_var = training.mean(axis=0).var(axis=0)
        rank = sorted(keep, key=lambda i: (-temporal_var[i], i))
    assert len(rank) >= 64
    return rank[:64]


def check_windows(path, frame, rows, groups, trajectory_ids, hours):
    width = frame.shape[1] - 2
    # Enumerate a trajectory's windows explicitly to decouple the check from training reshapes.
    windows = [(row, start) for row in rows for start in range(width)]
    idx, start = np.asarray(windows).T
    assert len(set((str(trajectory_ids[i]), int(s)) for i, s in windows)) == len(windows)
    assert np.all(hours[start+1] - hours[start] == 24) and np.all(hours[start+2] - hours[start] == 48)
    with np.load(path, allow_pickle=False) as d:
        np.testing.assert_array_equal(d["groups"], groups[idx])
        np.testing.assert_array_equal(d["actual"], start)
        errors = {}
        for lag, key in enumerate(("origin", "middle", "truth")):
            diff = d[key] - frame[idx, start + lag]
            assert diff.shape == (len(windows), 64) and np.isfinite(diff).all()
            errors[key] = float(np.abs(diff).max())
            assert errors[key] < 1e-9, (str(path), key, errors[key])
    return {"queries": len(windows), "histories": len(rows), "max_abs_difference": errors}


def archived_replay(test, previous):
    sys.path.insert(0, str(previous.resolve()))
    from model import World
    old = json.loads((previous / "scores.json").read_text())["metrics"]
    weights = World.load(previous / "weights.npz")
    direct = World.load(previous / "direct-weights.npz")
    mapping = (("root_open", "open", weights, (24.,24.)),
               ("root_direct", "direct_same", weights, (48.,)),
               ("previous_tuned_direct", "direct", direct, (48.,)))
    result = {}
    with np.load(test, allow_pickle=False) as d:
        for key, old_key, w, schedule in mapping:
            replay = w.rollout(d["origin"], w.a["genes"], schedule)[0][:,-1]
            diff = float(np.max(np.abs(replay - d[key])))
            err = np.sqrt(np.mean(np.square(d[key] - d["truth"]), axis=1))
            by = {g: float(err[d["groups"] == g].mean()) for g in sorted(set(d["groups"]))}
            metric = old[old_key]
            assert set(metric["groups"]) == set(by)
            metric_diff = max([abs(by[g] - metric["groups"][g]) for g in by] +
                              [abs(np.mean(list(by.values())) - metric["macro"])])
            assert diff < 1e-8 and metric_diff < 1e-8, (key, diff, metric_diff)
            result[key] = {"old_metric": old_key, "max_prediction_difference": diff,
                           "max_score_difference": float(metric_diff), "query_rmse_macro": float(np.mean(list(by.values())))}
    return result


def audit(args):
    proof = {"sources": {}, "folds": {}}
    for study in ("cuomo", "strober", "tcell", "sleep", "rat"):
        cu = study == "cuomo"
        source = args.cuomo if cu else args.source / (study + ".npz")
        digest = sha256(source.read_bytes()).hexdigest()
        if study in PINNED:
            assert digest == PINNED[study], (study, digest)
        with np.load(source, allow_pickle=False) as data:
            if cu:
                x, groups, roles, donors, ids = [data["Cuomo_" + k] for k in ("x","group","split","donor","rows")]
                with np.load(args.previous / "weights.npz") as old:
                    genes = old["genes"]
                hours = np.r_[0, np.cumsum(data["Cuomo_hours"])]
                included = np.isin(roles, ["train", "dev", "test"])
                assert set(roles[included]) == {"train","dev","test"}
                for g in (groups, donors):
                    assert all(len(set(roles[included & (g == v)])) == 1 for v in set(g[included]))
            else:
                x, groups, ids, genes, hours = [data[k] for k in ("x","groups","ids","genes","times")]
        assert x.shape == (len(groups), len(hours), len(genes)) and np.isfinite(x).all()
        assert len(set(ids)) == len(groups) and len(set(genes)) == len(genes)
        np.testing.assert_array_equal(hours, 24 * np.arange(len(hours)))
        proof["sources"][study] = {"sha256": digest, "matches_pinned_hash": study in PINNED,
                                   "shape": list(x.shape), "unique_groups": len(set(groups))}
        if cu:
            proof["sources"][study]["source_role_counts"] = {
                str(v): int(np.sum(roles == v)) for v in np.unique(roles)}
        for method in (("temporal",) if cu else ("temporal", "hash")):
            checked = []
            for fold in range(1 if cu else 3):
                role = roles if cu else partition(study, groups, fold)
                split = {k: sorted(set(groups[role == k])) for k in ("train","dev","test")}
                folder = args.runs / study / method / ("fold" + str(fold))
                frozen = json.loads((folder / "frozen.json").read_text())
                assert split == frozen["roles"]
                if cu:
                    picked, frame = genes, x
                else:
                    indices = feature_indices(x, genes, role, method)
                    picked = genes[indices]
                    subset = x[..., indices].astype(float)
                    frame = (subset - subset.mean(axis=2, keepdims=True)) / np.maximum(
                        subset.std(axis=2, keepdims=True), 1e-8)
                assert len(picked) == 64 and list(picked) == frozen["features"]
                assert list(picked) == json.loads((folder / "details.json").read_text())["features"]
                with np.load(folder / "base.npz") as base:
                    np.testing.assert_array_equal(base["genes"], picked)
                record = {k: check_windows(folder / (k + ".npz"), frame, np.flatnonzero(role == k),
                                           groups, ids, hours) for k in ("dev","test")}
                record["groups"] = {k: len(v) for k,v in split.items()}
                proof["folds"][f"{study}/{method}/fold{fold}"] = record
                checked.extend(split["test"])
                if cu:
                    proof["historical_cuomo"] = archived_replay(folder / "test.npz", args.previous)
            if not cu:
                assert sorted(checked) == sorted(set(groups))
    assert len(proof["folds"]) == 25
    args.out.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("Verified 25 folds, all development/test windows and three historical Cuomo routes:", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "source", "cuomo", "previous", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    audit(parser.parse_args())
