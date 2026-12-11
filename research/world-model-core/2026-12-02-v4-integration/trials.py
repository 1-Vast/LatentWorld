"""Cross-fitted, ten-round residual prediction for two archived paired RNA panels."""
import argparse
import hashlib
import json
import pickle
from itertools import combinations
from pathlib import Path

import numpy as np


DONORS = Path("/root/autodl-tmp/lcw_three_tests_20261202a/donors.npz")
CLONES = Path("/root/autodl-tmp/lcw_stage3_evidence_20261202c/inputs/eval-panel.npz")
EXPECTED = {
    "donor": "8e95e6616463798f9c9b14e04ba7f550671494e3311d17425a41f656f96752ea",
    "clone": "853f3eab60a2a0f1fed28ef7529335fb4d5542f86e5a132fcb27fbe7adfa5719",
}
ARMS = ["IL4", "IL10", "MP", "AZM"]
PAIRS = list(combinations(range(4), 2))
# Each tuple describes a new learner of the incumbent's training residuals.
ROUNDS = [
    ("linear", 4., .50), ("rank1", 2., .40), ("unit_weight", 2., .45),
    ("rbf", 1., .40), ("reliability", 3., .50), ("winsor", 2., .40),
    ("cosine", 2., .40), ("spectral", 2., .50), ("mixed", 2., .45),
    ("neighbor", 1., .40),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def splits(ids, strata, n, salt):
    result = np.zeros(len(ids), int)
    for group in np.unique(strata):
        rows = np.flatnonzero(strata == group)
        ordered = sorted(rows, key=lambda i: hashlib.sha256(f"{salt}/{ids[i]}".encode()).digest())
        result[ordered] = np.arange(len(rows)) % n
    return result


def load_panel(name, path):
    with np.load(path, allow_pickle=False) as f:
        if name == "donor":
            ids = np.unique(f["donor"])
            assert len(ids) == 12
            group = np.array([int(n.startswith("C")) for n in ids])
            assert np.array_equal(np.bincount(group), [6, 6])
            values, donor, labels = f["x"], f["donor"], f["action"]
            def table(action):
                rows = [np.flatnonzero((donor == unit) & (labels == action)) for unit in ids]
                assert all(len(row) == 1 for row in rows)
                return values[np.concatenate(rows)].astype(float)
            arms = np.stack([table(a) for a in ARMS], axis=1)
            y = np.stack([arms[:, a]-arms[:, b] for a, b in PAIRS], axis=1)
            return dict(ids=ids, group=group, x=group[:, None].astype(float),
                        m=arms.mean(1), y=y, aux=table("No Tx"), genes=f["probe"],
                        mid_ok=np.ones(len(ids), bool), end_ok=np.ones(len(ids), bool), k=3)
        x, count, ids = f["x"], f["count"], f["clone"]
        start = count[:, 0] > 0
        mid = (count[:, [1, 2]] > 0).all(1)
        end = (count[:, [3, 4]] > 0).all(1)
        keep = start & (mid | end)
        assert len(np.unique(ids)) == len(ids) and end[start].sum() == 44 and (start & mid & end).sum() == 15
        return dict(ids=ids[keep], group=(2*mid[keep]+end[keep]).astype(int), x=x[keep, 0],
                    m=(x[keep, 1]-x[keep, 2]), y=(x[keep, 3]-x[keep, 4])[:, None],
                    mid_ok=mid[keep], end_ok=end[keep], genes=f["gene"], k=5)


def fold_panel(d, name, train):
    # Only primary contrasts from fitting donors determine the feature panel.
    if name == "donor":
        panel = np.argsort(-d["y"][train].var(axis=0).mean(axis=0), kind="stable")[:256]
    else:
        panel = np.arange(len(d["genes"]))
    ds = dict(d, y=d["y"][:, :, panel], m=d["m"][:, panel], genes=d["genes"][panel])
    if name == "donor":
        ds["aux"] = d["aux"][:, panel]
    return ds, panel


def kernel(a, b, kind):
    linear = a @ b.T / a.shape[1]
    if kind == "cosine":
        aa = np.maximum(np.linalg.norm(a, axis=1), 1e-12)
        bb = np.maximum(np.linalg.norm(b, axis=1), 1e-12)
        return linear * a.shape[1] / aa[:, None] / bb
    if kind in ("rbf", "mixed", "neighbor"):
        dist = np.maximum((a*a).mean(1)[:, None] + (b*b).mean(1) - 2*linear, 0)
        rbf = np.exp(-.5*dist)
        return (rbf+linear)/2 if kind == "mixed" else rbf
    return linear


def fit_read(x, y, kind="linear", penalty=4.):
    """Return a zero-training-mean increment. Separate callers retain the response mean."""
    mx, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.
    z = (x-mx)/scale
    residual = y-y.mean(0)
    weights = np.ones(len(z))
    if kind in ("rank1", "spectral"):
        u, s, v = np.linalg.svd(residual, full_matrices=False)
        if kind == "rank1":
            residual = (u[:, :1]*s[:1]) @ v[:1]
        else:
            positive = s[s > 1e-10]
            threshold = np.median(positive)**2 if len(positive) else 1.
            residual = (u*(s**3/(s**2+threshold))) @ v
    elif kind == "unit_weight":
        length = np.sqrt((residual**2).mean(1))
        weights = np.minimum(1., np.median(length)/np.maximum(length, 1e-12))
        weights = np.maximum(weights, .05)
    elif kind == "winsor":
        low, high = np.quantile(residual, [.15, .85], axis=0)
        residual = np.clip(residual, low, high)
    k = kernel(z, z, kind)
    if kind == "neighbor":
        coef = residual
        offset = (k/k.sum(1, keepdims=True) @ coef).mean(0)
    else:
        ktrain = k-k.mean(0)-k.mean(1, keepdims=True)+k.mean()
        coef = np.linalg.solve(ktrain+np.diag(penalty/weights), residual-residual.mean(0))
        if kind == "reliability":
            signal = ((ktrain @ coef)**2).mean(0)
            noise = ((residual-ktrain @ coef)**2).mean(0)/len(z)
            coef *= .1+.9*signal/(signal+noise+1e-12)
        offset = k.mean(0)
    return dict(kind=kind, mx=mx, scale=scale, support=z, coef=coef, offset=offset)


def read(w, x):
    k = kernel((x-w["mx"])/w["scale"], w["support"], w["kind"])
    if w["kind"] == "neighbor":
        return k/np.maximum(k.sum(1, keepdims=True), 1e-250) @ w["coef"]-w["offset"]
    centered = k-k.mean(1, keepdims=True)-w["offset"]+w["offset"].mean()
    return centered @ w["coef"]


def make_inputs(d, pool, query):
    """The readout learns from out-of-fold predictions of the intermediate quantity."""
    fit_rows = pool[d["end_ok"][pool]]
    qs = splits(d["ids"][pool], d["group"][pool], 2, "v4-inner")
    stage = np.empty((len(fit_rows), d["m"].shape[1]))
    records = []
    for i in range(2):
        rows = pool[(qs != i) & d["mid_ok"][pool]]
        dest = np.flatnonzero(np.isin(fit_rows, pool[qs == i]))
        assert len(rows) and not np.intersect1d(rows, fit_rows[dest]).size
        w = fit_read(d["x"][rows], d["m"][rows], penalty=2.)
        stage[dest] = read(w, d["x"][fit_rows[dest]])
        records.append(dict(training=rows, destination=fit_rows[dest], model=w))
    rows = pool[d["mid_ok"][pool]]
    w = fit_read(d["x"][rows], d["m"][rows], penalty=2.)
    deploy = read(w, d["x"][query])
    state = dict(inner=records, encoder=w, encoder_rows=rows, mid_mean=d["m"][rows].mean(0))
    return fit_rows, {"stage": (stage, deploy), "direct": (d["x"][fit_rows], d["x"][query])}, state


def unit_loss(p, y):
    return np.sqrt(((p-y)**2).mean(-1)).mean(-1)


def boost(x, y, test_x, dev_y=None, decisions=None):
    """Fit a residual learner only after the preceding candidate has been adjudicated."""
    shape = y.shape[1:]
    flat = y.reshape(len(y), -1)
    mean = flat.mean(0)
    incumbent = np.tile(mean, (len(x), 1))
    query = np.tile(mean, (len(test_x), 1))
    models, trials, log = [], {"base": query.reshape(-1, *shape).copy()}, []
    for i, (kind, penalty, rate) in enumerate(ROUNDS):
        if decisions is not None and not decisions[i]:
            continue
        w = fit_read(x, flat-incumbent, kind, penalty)
        proposal = query + rate*read(w, test_x)
        if decisions is None:
            current = float(unit_loss(query.reshape(-1, *shape), dev_y).mean())
            loss = float(unit_loss(proposal.reshape(-1, *shape), dev_y).mean())
            delta = float(np.max(np.abs(proposal-query)))
            if not np.isfinite(loss) or delta <= 1e-10:
                raise ValueError(f"Inactive or invalid development candidate {i+1}: {kind}, {delta}, {loss}")
            accepted = loss < current-1e-10
            trials[f"r{i+1:02}"] = proposal.reshape(-1, *shape).copy()
            log.append(dict(round=i+1, method=kind, penalty=penalty, rate=rate, prior=current,
                            loss=loss, activity=delta, accept=accepted))
        else:
            accepted = True
        if accepted:
            incumbent += rate*read(w, x)
            query = proposal
        models.append(dict(round=i+1, rate=rate, accept=accepted, fit=w))
    return query.reshape(-1, *shape), dict(mean=mean, shape=shape, models=models), trials, log


def predict_head(state, x):
    y = np.tile(state["mean"], (len(x), 1))
    for model in state["models"]:
        if model["accept"]:
            y += model["rate"]*read(model["fit"], x)
    return y.reshape(-1, *state["shape"])


def fixed(x, y, test):
    flat = y.reshape(len(y), -1)
    w = fit_read(x, flat)
    return (flat.mean(0)+read(w, test)).reshape(len(test), *y.shape[1:]), w


def wrong_scores(pred, y, eligible, strata):
    """Return pairwise losses: row is the target unit, column supplies the wrong state."""
    dist = np.sqrt(((y[:, None]-pred[None, :])**2).mean(-1)).mean(-1)
    valid = eligible[:, None] & eligible[None, :] & (strata[:, None] == strata[None, :])
    valid &= ~np.eye(len(y), dtype=bool)
    return np.where(valid, dist, np.nan)


def run_fold(name, data, fold, f, out):
    k = data["k"]
    pool = np.flatnonzero((fold != f) & (fold != (f+1) % k))
    valid = np.flatnonzero(fold == (f+1) % k)
    test = np.flatnonzero((fold == f) & data["end_ok"])
    dv = valid[data["end_ok"][valid]]
    d, panel = fold_panel(data, name, pool)
    tr, features, enc = make_inputs(d, pool, dv)
    trace, weights = {}, dict(dev_encoder=enc)
    development = dict(ids=d["ids"][dv], y=d["y"][dv])
    for label, (x, q) in features.items():
        _, weights["dev_"+label], proposals, trace[label] = boost(x, d["y"][tr], q, d["y"][dv])
        development.update({label+"_"+key: val for key, val in proposals.items()})
    np.savez_compressed(out/"dev.npz", **development)
    write_json(out/"trace.json", trace)
    train, features, enc = make_inputs(d, np.sort(np.r_[pool, valid]), test)
    weights.update(final_encoder=enc, ids=d["ids"], fold=fold, panel=panel,
                   pool=pool, validation=valid, test=test, dev_target=tr, final_target=train)
    truth = d["y"][test]
    base = np.broadcast_to(d["y"][train].mean(0), truth.shape)
    p = dict(ids=d["ids"][test], row=test, y=truth, mean=base, residual_y=truth-base,
             genes=d["genes"], predicted_mid=features["stage"][1])
    for label, (x, q) in features.items():
        decisions = [step["accept"] for step in trace[label]]
        p[label], head, _, _ = boost(x, d["y"][train], q, decisions=decisions)
        weights[label] = head
        np.testing.assert_allclose(p[label], predict_head(head, q))
    p["fixed_direct"], weights["fixed_direct"] = fixed(d["x"][train], d["y"][train], d["x"][test])
    p["fixed_stage"], weights["fixed_stage"] = fixed(features["stage"][0], d["y"][train], features["stage"][1])
    all_rows = np.ones(len(test), bool)
    strata = d["group"][test] if name == "donor" else np.zeros(len(test), int)
    p["wrong_stage_loss"] = wrong_scores(p["stage"], truth, all_rows, strata)
    if name == "donor":
        p["diagnostic"], weights["diagnostic"] = fixed(d["aux"][train], d["y"][train], d["aux"][test])
        p["diagnostic_valid"] = all_rows
    else:
        use = d["mid_ok"][test]
        p["diagnostic_valid"] = use
        p["diagnostic"] = np.full_like(truth, np.nan)
        p["diagnostic"][use] = predict_head(weights["stage"], d["m"][test[use]]-enc["mid_mean"])
        p["observed_mid"] = np.where(use[:, None], d["m"][test], np.nan)
        # Independent measured-state readout avoids a constant deployment head hiding measured signal.
        pairs = train[d["mid_ok"][train]]
        p["teacher"] = np.full_like(truth, np.nan)
        p["teacher"][use], weights["teacher"] = fixed(d["m"][pairs], d["y"][pairs], d["m"][test[use]])
        weights["teacher_rows"] = pairs
        p["teacher_wrong_loss"] = wrong_scores(p["teacher"], truth, use, strata)
    p["wrong_diagnostic_loss"] = wrong_scores(p["diagnostic"], truth, p["diagnostic_valid"], strata)
    np.savez_compressed(out/"test.npz", **p)
    with (out/"fit.pkl").open("wb") as stream:
        pickle.dump(weights, stream, protocol=4)
    return p, trace


def paired(delta):
    delta = np.asarray(delta)
    delta = delta[np.isfinite(delta)]
    if not len(delta):
        return dict(n=0)
    draws = np.random.default_rng(481).choice(delta, (5000, len(delta)), replace=True)
    return dict(n=len(delta), difference=float(delta.mean()), wins=int((delta < -1e-10).sum()),
                ties=int((abs(delta) <= 1e-10).sum()), ci95=np.percentile(draws.mean(1), [2.5, 97.5]).tolist())


def summarize(rows):
    keys = ["mean", "fixed_direct", "direct", "fixed_stage", "stage", "diagnostic"]
    if "teacher" in rows[0]:
        keys.append("teacher")
    losses = {k: np.concatenate([unit_loss(p[k], p["y"]) for p in rows]) for k in keys}
    result = dict(n=len(losses["stage"]), rmse={k: float(np.nanmean(v)) for k, v in losses.items()},
                  stage_minus={k: paired(losses["stage"]-losses[k]) for k in ("mean","fixed_direct","direct")},
                  diagnostic_minus_stage=paired(losses["diagnostic"]-losses["stage"]))
    for key, own in [("wrong_stage_loss","stage"), ("wrong_diagnostic_loss","diagnostic"),
                     ("teacher_wrong_loss","teacher")]:
        if key not in rows[0]:
            continue
        wrong = []
        for p in rows:
            matrix = p[key]
            n = np.isfinite(matrix).sum(1)
            wrong.append(np.divide(np.nansum(matrix, 1), n, out=np.full(len(n), np.nan), where=n>0))
        result[own+"_minus_wrong"] = paired(losses[own]-np.concatenate(wrong))
    actual = sum(float(((p["y"]-p["mean"])**2).sum()) for p in rows)
    error = sum(float(((p["y"]-p["stage"])**2).sum()) for p in rows)
    result["residual_r2"] = 1-error/actual
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donors", type=Path, default=DONORS)
    parser.add_argument("--clones", type=Path, default=CLONES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {"donor": args.donors, "clone": args.clones}
    hashes = {key: sha(path) for key, path in paths.items()}
    if hashes != EXPECTED:
        raise ValueError(f"Input bytes differ from frozen research archives: {hashes}")
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    receipt = dict(inputs=hashes, code=sha(Path(__file__)), numpy=np.__version__, actions=ARMS, pairs=PAIRS)
    write_json(args.out/"receipt.json", receipt)
    for name, path in paths.items():
        d = load_panel(name, path)
        fold = splits(d["ids"], d["group"], d["k"], "v4-outer")
        rows, traces = [], []
        for f in range(d["k"]):
            out = args.out/f"{name}-fold{f}"
            out.mkdir(exist_ok=True)
            p, trace = run_fold(name, d, fold, f, out)
            rows.append(p)
            traces.append(trace)
            print(name, f, len(p["ids"]), flush=True)
        assert np.array_equal(np.sort(np.concatenate([p["ids"] for p in rows])), np.sort(d["ids"][d["end_ok"]]))
        report[name] = summarize(rows)
        report[name]["accepted_folds"] = {key: [sum(int(t[key][i]["accept"]) for t in traces)
                                             for i in range(10)] for key in ("stage", "direct")}
    write_json(args.out/"summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
