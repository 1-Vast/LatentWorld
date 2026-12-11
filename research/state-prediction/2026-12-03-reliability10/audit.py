"""Independently reconstruct source windows, candidate selection and held-out metrics."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def group_scores(pred, y, groups):
    require(pred.shape == y.shape and np.isfinite(pred).all(), "Invalid prediction shape or nonfinite value")
    errors = np.sqrt(np.mean((np.asarray(pred, dtype=float) - y.astype(float)) ** 2, axis=1))
    return {str(k): float(errors[groups == k].mean()) for k in np.unique(groups)}


def mean(values):
    return float(np.mean(list(values)))


def comparisons(metrics):
    out = {}
    for baseline in ("direct", "same_direct", "ridge", "weighted_ridge", "plain", "shuffled", "precision", "prev_open", "prev_direct"):
        if baseline not in metrics:
            continue
        groups = sorted(metrics["open"])
        delta = np.array([metrics["open"][g] - metrics[baseline][g] for g in groups])
        # Keep both predictions for each group paired in every bootstrap draw.
        rng = np.random.default_rng(666)
        ci = np.quantile(rng.choice(delta, (10000, len(groups)), replace=True).mean(1), [.025, .975])
        out[baseline] = dict(estimand="open minus comparator RMSE", mean_difference=float(delta.mean()),
                             by_group=dict(zip(groups, delta.tolist())), groups=len(groups),
                             open_wins=int((delta < 0).sum()), paired_group_bootstrap95=ci.tolist() if len(groups) > 1 else None)
    return out


def verify_roles(source, freeze):
    ids = source["ids"].astype(str)
    index = {v: i for i, v in enumerate(ids)}
    require(len(index) == len(ids), "Duplicate source trajectory IDs")
    roles = {}
    for name in ("train", "dev", "test"):
        members = freeze["roles"][name]
        require(len(members) == len(set(members)) > 0, f"Duplicate or empty {name} IDs")
        roles[name] = np.array([index[v] for v in members], dtype=int)
    physical = source.get("culture_ids", source["groups"])
    axes = {"ids": ids, "culture_or_study": physical}
    if "donor_ids" in source:
        axes["donor"] = source["donor_ids"]
    summary = {}
    for name, axis in axes.items():
        by = {r: sorted(set(axis[ix].astype(str))) for r, ix in roles.items()}
        for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
            overlap = set(by[a]) & set(by[b])
            require(not overlap, f"{name} overlap for {a}/{b}: {sorted(overlap)}")
        summary[name] = by
    return index, roles, physical, summary


def verify_windows(data, source, features, role_indices, id_to_row, physical, fields):
    ids, stages, group = (data[k] for k in ("ids", "stage", "groups"))
    require(ids.ndim == stages.ndim == group.ndim == 1 and len(ids) == len(stages) == len(group),
            "Invalid query metadata axes")
    require(np.equal(stages, stages.astype(int)).all(), "Noninteger query origin")
    stages = stages.astype(int)
    t = source["times"]
    np.testing.assert_array_equal(t, np.arange(len(t)) * 24)
    rows = np.array([id_to_row[str(i)] for i in ids])
    require((stages >= 0).all() and (stages < len(t)-2).all(), "Invalid 48h window")
    np.testing.assert_array_equal(physical[rows], group)
    if "mid_count" in data:
        observed_plates = np.isfinite(source["rep"][:, :, :, features[0]]).sum(axis=2)
        np.testing.assert_array_equal(data["mid_count"], observed_plates[rows, stages+1])
    x = source["x"][:, :, features].astype(float)
    present = np.isfinite(x).all(axis=2)
    expected = {(int(row), s) for row in role_indices for s in range(len(t)-2) if present[row, s:s+3].all()}
    actual = list(zip(rows.tolist(), stages.tolist()))
    require(len(set(actual)) == len(actual) and set(actual) == expected,
            f"Window coverage mismatch: {len(expected)} expected; {len(actual)} recorded; "
            f"missing {sorted(expected-set(actual))[:8]}; extra {sorted(set(actual)-expected)[:8]}")
    differences = {}
    for key, offset in fields:
        original = x[rows, stages+offset]
        normalized = (original-original.mean(axis=1, keepdims=True)) / np.maximum(original.std(axis=1, keepdims=True), 1e-8)
        require(data[key].shape == normalized.shape, f"{key} matrix has incorrect axes")
        np.testing.assert_allclose(data[key], normalized, rtol=2e-6, atol=5e-6, err_msg=key)
        differences[key] = float(np.abs(data[key]-normalized).max())
    return differences


def development(freeze, data):
    audit = {}
    for route in ("open", "direct"):
        def score(key):
            return mean(group_scores(data[key], data["y"], data["groups"]).values())
        best = score(route+"_start")
        incumbent = data[route+"_start"]
        config = None
        trace = freeze["dev_trace"][route]
        require(len(trace) == 10, f"{route} needs ten development candidates")
        records = []
        for i, row in enumerate(trace, 1):
            trial = score(f"{route}_r{i:02d}")
            np.testing.assert_allclose([row["before"], row["candidate"]], [best, trial], rtol=2e-6, atol=1e-7)
            accepted = trial < best - 1e-12
            require(bool(row["accepted"]) == bool(accepted), f"Wrong {route} decision in round {i}")
            if "change" in row:
                np.testing.assert_allclose(row["change"], np.max(np.abs(data[f"{route}_r{i:02d}"]-incumbent)), atol=1e-10)
            records.append(dict(round=i, before=best, candidate=trial, accepted=bool(accepted)))
            if accepted:
                best = trial
                incumbent = data[f"{route}_r{i:02d}"]
                config = row.get("proposed")
        if route in data:
            np.testing.assert_array_equal(incumbent, data[route])
        if config is not None:
            require(config == freeze["settings"][route], f"Frozen {route} config differs from final accepted candidate")
        audit[route] = dict(selected_score=best, rounds=records)
    return audit


def fold_audit(folder, source):
    freeze = json.loads((folder/"freeze.json").read_bytes())
    dev, test = load(folder/"dev.npz"), load(folder/"results.npz")
    index, roles, physical, by_role = verify_roles(source, freeze)
    source_genes = source["genes"].astype(str).tolist()
    names = freeze["features"]
    require(len(names) == len(set(names)) == 64 and len(source_genes) == len(set(source_genes)), "Invalid feature IDs")
    np.testing.assert_array_equal(test["genes"], names)
    if folder.parent.name == "cuomo" and folder.name == "fresh":
        require(hashlib.sha256(("\n".join(names)+"\n").encode()).hexdigest()
                == "59a646a9275db6acbceb51651b8951f2d07c7f64b251c8f39adc55442c1c1de0",
                "Fresh Cuomo feature order differs from previous published weights")
        require(by_role["culture_or_study"]["test"] == ["expt_21", "expt_34", "expt_37"],
                "Cuomo fresh test cultures differ from the protocol")
        require(by_role["culture_or_study"]["dev"] == ["expt_43", "expt_44", "expt_45"],
                "Cuomo development cultures differ from the protocol")
    indices = [source_genes.index(n) for n in names]
    complete = np.isfinite(source["x"]).all(axis=(1, 2))
    observed = np.isfinite(source["x"]).all(axis=2)
    triples = (observed[:, :-2] & observed[:, 1:-1] & observed[:, 2:]).any(1)
    if folder.name == "fresh":
        test_group = np.isin(physical, ["expt_21", "expt_34", "expt_37"])
        dev_group = np.isin(physical, ["expt_43", "expt_44", "expt_45"])
        donor = source["donor_ids"]
        valid = dict(test=test_group & triples,
                     dev=dev_group & complete & ~np.isin(donor, donor[test_group]),
                     train=~(test_group | dev_group) & complete & ~np.isin(donor, donor[test_group | dev_group]))
        selection = "previous 64 genes, ordered"
    else:
        order = sorted(set(physical), key=lambda group: hashlib.sha256(("repeat/"+str(group)).encode()).digest())
        number = int(folder.name.removeprefix("fold"))
        test_group = physical == order[number]
        dev_group = physical == order[(number+1) % len(order)]
        valid = dict(test=test_group & triples, dev=dev_group & complete, train=~(test_group | dev_group) & complete)
        train = source["x"][valid["train"]]
        avg = train.mean((0, 1))
        kept = np.flatnonzero((avg >= np.median(avg)) & (train.var((0, 1)) > 1e-10))
        temporal = kept[np.argsort(-train.mean(0).var(0)[kept], kind="stable")[:64]].tolist()
        hashed = sorted(kept, key=lambda i: hashlib.sha256(source_genes[i].encode()).digest())[:64]
        require(indices in (temporal, hashed), "Feature list cannot be reproduced from training-only measurements")
        selection = "temporal" if indices == temporal else "hash"
    for role, mask in valid.items():
        np.testing.assert_array_equal(np.sort(roles[role]), np.flatnonzero(mask))
    changes = {}
    for name, arrays, fields in (("dev", dev, tuple((k, s) for k,s in (("x0",0),("middle",1),("y",2)) if k in dev)),
                                 ("test", test, (("x0", 0), ("middle", 1), ("y", 2)))):
        changes[name] = verify_windows(arrays, source, indices, roles[name], index, physical, fields)
    trace = development(freeze, dev)
    posterior = test["p"]
    require(posterior.shape == (len(test["y"]), len(source["times"])-2), "Posterior axes differ from candidate schedules")
    require(np.isfinite(posterior).all() and (posterior >= 0).all() and (posterior <= 1+1e-7).all(),
            "Invalid stage probabilities")
    np.testing.assert_allclose(posterior.sum(axis=1), 1, atol=1e-6, rtol=0)
    required = {"open", "direct", "same_direct", "ridge", "plain", "shuffled", "precision", "oracle", "restart"}
    require(required.issubset(test), f"Missing frozen routes: {sorted(required - test.keys())}")
    excluded = {"x0", "middle", "y", "p", "stage", "groups", "ids", "genes"}
    metrics = {key: group_scores(val, test["y"], test["groups"])
               for key, val in test.items() if key not in excluded and val.shape == test["y"].shape}
    require(required <= metrics.keys(), "Invalid frozen prediction axes")
    if folder.parent.name == "cuomo":
        require({"prev_open", "prev_direct"} <= metrics.keys(), "Missing previous Cuomo predictions")
    if (folder/"metrics.json").exists():
        submitted = json.loads((folder/"metrics.json").read_bytes())
        require(set(submitted) == set(metrics), "Reported metrics omit a route or contain an unknown route")
        for key, by in metrics.items():
            require(set(submitted[key]["groups"]) == set(by), f"{key} group identities disagree")
            np.testing.assert_allclose([submitted[key]["groups"][g] for g in by] + [submitted[key]["macro"]],
                                       list(by.values()) + [mean(by.values())], atol=1e-10, rtol=1e-9)
    info = dict(role_ids=by_role, source_max_abs_error=changes, feature_selection=selection, dev_trace=trace,
                test_queries=len(test["y"]), test_start_counts=dict(Counter(map(str, test["stage"]))),
                actual_origin_argmax_accuracy=float(np.mean(posterior.argmax(axis=1) == test["stage"])),
                metrics={k: {"macro": mean(v.values()), "by_group": v} for k, v in metrics.items()},
                comparisons=comparisons(metrics), settings=freeze["settings"],
                input_sha256={f: sha(folder/f) for f in ("dev.npz", "results.npz", "freeze.json")})
    return info, metrics, set(physical[roles["test"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "input-root", "out"):
        ap.add_argument("--"+key, type=Path, required=True)
    args = ap.parse_args()
    report = {"folds": {}, "studies": {}, "errors": []}
    for domain in sorted(p for p in args.run.iterdir() if p.is_dir()):
        source_path = args.input_root/(domain.name+".npz")
        if not source_path.is_file():
            continue
        folders = sorted(p for p in domain.iterdir() if p.is_dir() and
                         (p.name.startswith("fold") or p.name == "fresh"))
        if not folders:
            continue
        source = load(source_path)
        coverage, merged = [], {}
        for folder in folders:
            key = f"{domain.name}/{folder.name}"
            try:
                receipt, metrics, test_groups = fold_audit(folder, source)
                report["folds"][key] = receipt
                coverage.extend(test_groups)
                for method, by in metrics.items():
                    merged.setdefault(method, {}).update(by)
            except (AssertionError, ValueError, KeyError, OSError) as err:
                report["errors"].append(f"{key}: {err}")
        if len(coverage) != len(set(coverage)):
            report["errors"].append(f"{domain.name}: repeated test group across folds")
        if folders[0].name.startswith("fold"):
            valid = np.isfinite(source["x"]).all(axis=2)
            usable = np.any(np.stack([valid[:,s:s+3].all(1) for s in range(valid.shape[1]-2)],axis=1),axis=1)
            expected = set(source.get("culture_ids", source["groups"])[usable])
            missing = expected - set(coverage)
            if missing:
                report["errors"].append(f"{domain.name}: missing held-out groups {sorted(missing)}")
        report["studies"][domain.name] = dict(source_sha256=sha(source_path), test_groups=sorted(set(coverage)),
            macro_rmse={k: mean(v.values()) for k, v in merged.items()}, comparisons=comparisons(merged) if merged else {})
    if not report["folds"]:
        report["errors"].append("No completed fold was verified")
    report["passed"] = not report["errors"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["passed"]:
        raise SystemExit("\n".join(report["errors"]))
    print(f"Verified {len(report['folds'])} folds.")


if __name__ == "__main__":
    main()
