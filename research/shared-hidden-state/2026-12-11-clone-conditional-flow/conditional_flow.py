"""Use real lineage endpoints to test equal-pooled-marginal conditional flows."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.io import mmread

from jerber import advance
from larry import ARMS, DAYS, TYPES, Raw, emp_fate, encode, fate_model, moment, pack, predict_ridge, q_emp, q_normal, transport, unpack
from larry_expression import MARKERS


FILES = {
    "metadata.txt.gz": "c91681cd71163b485ce3f740004b06972478a104319240200c990dc2feceba33",
    "clone_matrix.mtx.gz": "e6adb5ca1d5ba90b5ac73bc140a47a3dbda420a4a6387b508012af43be4f4e68",
    "gene_names.txt.gz": "61f02cca1813e00dfe6563d856a39e5fa9e703f52671dc3ae65d5dd98c40d8c9",
    "normed_counts.mtx.gz": "df86b0efce1b20c57faadb279840e73bc98ec5c3979f9d26c58bca85e1d35dbc",
}
DIFFUSIONS = (0., .1, .4, 1.6)


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rna(source, out):
    for name, expected in FILES.items():
        assert file_hash(source / name) == expected, name
    meta = pd.read_csv(source / "metadata.txt.gz", sep="\t")
    clones = mmread(source / "clone_matrix.mtx.gz").tocsc()
    assert clones.shape[1] == len(meta)
    measured = np.diff(clones.indptr) == 1
    code = np.full(len(meta), -1, dtype=int)
    code[measured] = clones.indices[clones.indptr[:-1][measured]]
    which_day = meta["Time point"].to_numpy()
    which_arm = meta["Cytokine condition"].to_numpy()
    stages = {0: np.flatnonzero(measured & (which_day == 2))}
    for a, arm in enumerate(ARMS):
        for j, day in enumerate(DAYS[1:]):
            stages[2*a+j+1] = np.flatnonzero(measured & (which_arm == arm) & (which_day == day))
    groups = {}
    for stage, ids in stages.items():
        ordered = ids[np.argsort(code[ids], kind="stable")]
        names, begins = np.unique(code[ordered], return_index=True)
        groups.update({(int(c), stage): subset for c, subset in zip(names, np.split(ordered, begins[1:]))})
    labels = np.array([TYPES.index(v) if v in TYPES else len(TYPES)-1 for v in meta["Cell type annotation"]])
    genes = pd.read_csv(source / "gene_names.txt.gz", header=None)[0].tolist()
    active_genes = {g.casefold() for g in MARKERS}
    chosen = np.array([i for i, g in enumerate(genes) if g.casefold() in active_genes])
    assert len(chosen) == 70
    names = [genes[i] for i in chosen]
    cache = out / "marker_panel.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as existing:
            assert existing["genes"].tolist() == names
            assert existing["source"].tolist() == list(FILES.values())
            expression = existing["expression"]
        assert expression.shape == (len(meta), len(chosen))
    else:
        positions = np.full(len(genes), -1, dtype=int)
        positions[chosen] = np.arange(len(chosen))
        allowed_rows = np.zeros(len(meta), dtype=bool)
        allowed_rows[np.concatenate(list(stages.values()))] = True
        expression = np.zeros((len(meta), len(chosen)), dtype=np.float32)
        rows_read = 0
        with gzip.open(source / "normed_counts.mtx.gz", "rb") as stream:
            header = stream.readline()
            while header.startswith(b"%"):
                header = stream.readline()
            assert tuple(map(int, header.split())) == (len(meta), len(genes), 95234935)
            for records in pd.read_csv(stream, sep=" ", names=["row", "gene", "value"],
                                       dtype={"row": "int32", "gene": "int32", "value": "float32"}, chunksize=800000):
                rows_read += len(records)
                i = records["row"].to_numpy()-1
                j = positions[records["gene"].to_numpy()-1]
                keep = allowed_rows[i] & (j >= 0)
                expression[i[keep], j[keep]] = np.log1p(records["value"].to_numpy()[keep])
        assert rows_read == 95234935 and np.any(expression[allowed_rows])
        np.savez_compressed(cache, expression=expression, genes=names, source=list(FILES.values()))
    return Raw(expression, labels, code, groups, stages, FILES), names


def transport_relative(pooled, drift, bias, reference_diffusion, d):
    def snapshot(t):
        return advance(pooled, t, drift, bias, reference_diffusion)

    def step(first, last):
        def derivative(t, flat):
            current = flat.reshape(2, 2)
            return (drift[:, None] * current +
                    (reference_diffusion - d) * np.linalg.solve(snapshot(t)[1], current)).ravel()
        result = solve_ivp(derivative, (first, last), np.eye(2).ravel(), rtol=1e-9, atol=1e-11)
        if not result.success:
            raise RuntimeError(result.message)
        return result.y[:, -1].reshape(2, 2)

    p1, p2 = snapshot(1), snapshot(2)
    first, last = step(0, 1), step(1, 2)
    np.testing.assert_allclose(last @ first, step(0, 2), atol=1e-8, rtol=1e-8)
    noise = p2[1] - last @ p1[1] @ last.T
    if np.linalg.eigvalsh(noise).min() < -1e-8:
        raise ValueError("The inferred stochastic law has invalid conditional covariance")
    return (pooled, p1, first), (p1, p2, last)


def push(state, rule):
    origin, future, phi = rule
    m, c = state
    inferred = future[1] + phi @ (c - origin[1]) @ phi.T
    return future[0] + phi @ (m - origin[0]), (inferred + inferred.T) / 2


def simplex(raw):
    p = np.maximum(raw, 0.0001)
    return p/p.sum(axis=-1, keepdims=True)


def train_direct(moments, raw, allowed, targets, arm, reader, observed, both=False):
    middle, final = 1+arm*2, 2+arm*2
    stages = (0, middle, final) if observed else (0, final)
    if both:
        stages = (0, 1, 2, 3, 4) if observed else (0, 2, 4)
    eligible = [c for c in allowed if all((c, stage) in moments for stage in stages)]

    def state_features(c):
        initial = pack(moments[c, 0])
        return np.r_[initial, pack(moments[c, middle])] if observed else initial

    x = np.stack([state_features(c) for c in eligible])
    z = np.stack([state_features(c) for c in targets])
    outcomes = np.stack([emp_fate(raw, raw.groups[c, final]) for c in eligible])
    fate = predict_ridge(x, outcomes, z)
    parameters = predict_ridge(x, np.stack([pack(moments[c, final]) for c in eligible]), z)
    gaussian = [unpack(v) for v in parameters]
    return {"direct": (simplex(fate), None),
            "direct_gaussian": (np.stack([reader(v) for v in gaussian]), np.stack([q_normal(v) for v in gaussian])),
            "common_empirical": (np.broadcast_to(outcomes.mean(0), fate.shape), None)}


def swap_ids(sizes):
    other = np.arange(len(sizes))
    for count in np.unique(sizes):
        src = np.flatnonzero(sizes == count)
        other[src] = np.roll(src, 1)
    return other


def forecast_states(states, reader):
    return np.stack([reader(s) for s in states]), np.stack([q_normal(s) for s in states])


def plan_direct_shrink(pooled, parameters, allowed, raw, moments, reader):
    chosen = [c for c in allowed if all((c, stage) in moments for stage in (0, 2, 4))]
    truth = np.array([[emp_fate(raw, raw.groups[c, s]) for c in chosen] for s in (2, 4)])
    rules = []
    for arm in range(2):
        first, last = transport_relative(pooled, parameters[0][arm], parameters[1][arm], parameters[2], 0.)
        rules.append((first[0], last[1], last[2] @ first[2]))

    def loss(retain):
        shape = [[reader(push(moments[c, 0], (a, b, retain * phi))) for c in chosen] for a,b,phi in rules]
        return float(-np.mean(np.sum(truth * np.log(simplex(np.array(shape))), axis=-1)))

    retain = min((0., .25, .5, .75, 1.), key=loss)
    return [(a, b, retain * phi) for a, b, phi in rules], retain


def pack_rule(rule):
    start, target, phi = rule
    return {"start": [v.tolist() for v in start], "target": [v.tolist() for v in target], "advance": phi.tolist()}


def run_fold(raw, test, how):
    use = (raw.codes >= 0) & (~np.isin(raw.codes, test))
    train_ids = {k: ids[use[ids]] for k, ids in raw.stages.items()}
    x = encode(raw, use, train_ids[0], how)
    pool = {stage: moment(x[ids]) for stage, ids in train_ids.items()}
    train = [(pool[s], pool[t], arm, 1., 1.) for arm in range(2)
             for s, t in ((0, arm*2+1), (arm*2+1, arm*2+2))]
    parameters = transport(train, True)
    observed_classes = np.r_[train_ids[2], train_ids[4]]
    reader = fate_model(x[observed_classes], raw.names[observed_classes])
    prior = pool[0][1]
    moments = {key: moment(x[ids], prior) for key, ids in raw.groups.items()}
    allowed = sorted(set(raw.codes[use]))
    direct_shrink, retain = plan_direct_shrink(pool[0], parameters, allowed, raw, moments, reader)
    eligible_update = [int(c) for c in test if (c, 1) in moments and (c, 3) in moments]
    origin = [moments[c, 0] for c in test]
    swaps = swap_ids(np.array([len(raw.groups[c, 0]) for c in test]))
    assert all(not np.isin(raw.codes[ids], test).any() for ids in train_ids.values())
    result = {"reference_d": float(parameters[2]), "direct_retention": retain,
              "pooled_reference_parameters": [parameters[0].tolist(), parameters[1].tolist(), float(parameters[2])],
              "test_clones": test.tolist(), "cut_observed_clones": eligible_update,
              "swapped_clone_count": int(np.count_nonzero(swaps != np.arange(len(swaps)))),
              "nontrivial_covariance_swaps": [], "arms": []}
    settings = {f"d_{d:g}": d for d in DIFFUSIONS}
    settings["reference"] = parameters[2]
    for arm in range(2):
        s4, s6 = 1+arm*2, 2+arm*2
        open_results = train_direct(moments, raw, allowed, test, arm, reader, False)
        open_results.update({"matched_"+k: v for k,v in train_direct(moments, raw, allowed, test,
                                                                   arm, reader, False, True).items()})
        open_results["direct_shrink"] = forecast_states([push(s, direct_shrink[arm]) for s in origin], reader)
        updates = train_direct(moments, raw, allowed, eligible_update, arm, reader, True) if eligible_update else {}
        if eligible_update:
            updates.update({"matched_"+k: v for k,v in train_direct(moments, raw, allowed, eligible_update, arm,
                                                                  reader, True, True).items()})
        state_archive, rules = {}, {}
        for label, d in settings.items():
            first, last = transport_relative(pool[0], parameters[0][arm], parameters[1][arm], parameters[2], d)
            rules[label] = [pack_rule(first), pack_rule(last)]
            pooled_middle = push(pool[0], first)
            for a, b in zip(push(pooled_middle, last), last[1]):
                np.testing.assert_allclose(a, b, atol=1e-11)
            mid = [push(s, first) for s in origin]
            variants = {label: mid}
            if label == "reference":
                result["nontrivial_covariance_swaps"].append(sum(np.max(abs(z[1]-mid[j][1])) > 1e-9
                                                                 for z,j in zip(mid,swaps)).item())
                variants["pooled"] = [last[0]] * len(mid)
                variants["mean_only"] = [(z[0], last[0][1]) for z in mid]
                variants["covariance_only"] = [(last[0][0], z[1]) for z in mid]
                variants["swap_covariance"] = [(z[0], mid[j][1]) for z, j in zip(mid, swaps)]
                variants["swap_increment"] = [(o[0]+mid[j][0]-origin[j][0], z[1])
                                               for o, z, j in zip(origin, mid, swaps)]
            for tag, state in variants.items():
                terminal = [push(s, last) for s in state]
                open_results[tag] = forecast_states(terminal, reader)
                state_archive[tag] = [[m.tolist(), c.tolist()] for m, c in state]
            if eligible_update:
                terminal = [push(moments[c, s4], last) for c in eligible_update]
                updates[label] = forecast_states(terminal, reader)
        truth = np.stack([emp_fate(raw, raw.groups[c, s6]) for c in test])
        endpoint = np.stack([q_emp(x[raw.groups[c, s6]]) for c in test])
        indices = [list(test).index(c) for c in eligible_update]

        def bundle(y, q, models):
            return {"truth": y.tolist(), "quantiles": q.tolist(),
                    "models": {k: [p.tolist(), None if qq is None else qq.tolist()] for k, (p, qq) in models.items()}}

        result["arms"].append({"open": bundle(truth, endpoint, open_results),
                               "updated": bundle(truth[indices], endpoint[indices], updates),
                               "cut_states": state_archive, "laws": rules,
                               "direct_shrink": pack_rule(direct_shrink[arm])})
    return result


def summarize(rows, budget):
    rows = [r for r in rows if r["arms"][0][budget]["truth"]]
    actual = np.concatenate([np.stack([a[budget]["truth"] for a in r["arms"]], axis=1) for r in rows])
    support = np.concatenate([np.stack([a[budget]["quantiles"] for a in r["arms"]], axis=1) for r in rows])
    output = {}
    for model in rows[0]["arms"][0][budget]["models"]:
        pred = np.concatenate([np.stack([a[budget]["models"][model][0] for a in r["arms"]], axis=1) for r in rows])
        pred = simplex(pred)
        true_difference = actual[:,0] - actual[:,1]
        diff = pred[:,0] - pred[:,1] - true_difference
        readout = rows[0]["arms"][0][budget]["models"][model][1]
        if readout is not None:
            q = np.concatenate([np.stack([a[budget]["models"][model][1] for a in r["arms"]], axis=1) for r in rows])
            spread = float(np.sqrt(np.mean((q-support)**2)))
        else:
            spread = None
        output[model] = {"mean_log_score": float(-np.mean(np.sum(actual * np.log(pred), axis=-1))),
                         "mean_brier": float(np.mean(1 + np.sum(pred**2 - 2*pred*actual, axis=-1))),
                         "branch_rmse": float(np.sqrt(np.mean(diff**2))),
                         "centered_branch_rmse": float(np.sqrt(np.mean((diff-diff.mean(0))**2))),
                         "quantile_rmse": spread}
    output["zero_branch"] = {"branch_rmse": float(np.sqrt(np.mean(true_difference**2))),
                             "centered_branch_rmse": float(np.sqrt(np.mean((true_difference-true_difference.mean(0))**2)))}
    return {"n_clones": len(actual), "models": output}


def main(source, out):
    out.mkdir(parents=True, exist_ok=True)
    raw, names = read_rna(source, out)
    complete = sorted(c for c, s in raw.groups if s == 0 and (c, 2) in raw.groups and (c, 4) in raw.groups)
    assert len(complete) == 44
    split = np.array_split(sorted(complete, key=lambda c:sha256(f"larry-v1-{c}".encode()).digest()), 5)
    finally_scored = {}
    for how in ("pca_d2", "pca_all"):
        traces = [run_fold(raw, test, how) for test in split]
        (out / f"{how}_complete.json").write_text(json.dumps(traces, allow_nan=False), encoding="utf-8")
        finally_scored[how] = {"open": summarize(traces, "open"), "updated": summarize(traces, "updated"),
                              "reference_d": [r["reference_d"] for r in traces],
                              "direct_retention": [r["direct_retention"] for r in traces],
                              "nontrivial_covariance_swap_counts": [r["nontrivial_covariance_swaps"] for r in traces],
                              "swapped_clone_counts": [r["swapped_clone_count"] for r in traces]}
    evidence = {"scores": finally_scored, "genes": names, "source_sha256": FILES}
    (out / "scores.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
