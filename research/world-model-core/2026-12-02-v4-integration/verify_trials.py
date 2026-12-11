"""Rebuild fold membership, RNA targets, intermediate predictions and scores from frozen archives."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import pickle

import numpy as np


INPUTS = {
    "donor": ("/root/autodl-tmp/lcw_three_tests_20261202a/donors.npz",
              "8e95e6616463798f9c9b14e04ba7f550671494e3311d17425a41f656f96752ea"),
    "clone": ("/root/autodl-tmp/lcw_stage3_evidence_20261202c/inputs/eval-panel.npz",
              "853f3eab60a2a0f1fed28ef7529335fb4d5542f86e5a132fcb27fbe7adfa5719"),
}
ARMS = ("IL4", "IL10", "MP", "AZM")
METHODS = ("linear", "rank1", "unit_weight", "rbf", "reliability", "winsor",
           "cosine", "spectral", "mixed", "neighbor")


def checked(a, b, label):
    np.testing.assert_equal(np.shape(a), np.shape(b), err_msg=label)
    np.testing.assert_allclose(a, b, atol=2e-9, rtol=1e-8, err_msg=label)


def read_panel(name, path):
    with np.load(path, allow_pickle=False) as d:
        if name == "donor":
            ids = np.unique(d["donor"])
            samples = dict(zip(zip(d["donor"], d["action"]), d["x"].astype(float)))
            assert len(ids) == 12 and len(samples) == len(d["x"])
            arms = np.array([[samples[i, a] for a in ARMS] for i in ids])
            y = np.stack([arms[:, a] - arms[:, b] for a, b in combinations(range(4), 2)], axis=1)
            strata = np.array([int(i.startswith("C")) for i in ids])
            assert sorted(np.bincount(strata)) == [6, 6]
            ok = np.ones(len(ids), bool)
            return ids, strata, strata[:, None].astype(float), arms.mean(1), y, ok, ok, d["probe"], np.stack([samples[i, "No Tx"] for i in ids])
        counts, rna = d["count"], d["x"]
        assert d["arms"].tolist() == ["G-csf", "M-csf"] and counts.shape == rna.shape[:2]
        mid = np.all(counts[:, 1:3] > 0, axis=1)
        end = np.all(counts[:, 3:5] > 0, axis=1)
        keep = (counts[:, 0] > 0) & (end | mid)
        ids = d["clone"][keep]
        assert len(np.unique(ids)) == len(ids) and end[keep].sum() == 44 and (end & mid & keep).sum() == 15
        return (ids, (2*mid+end)[keep], rna[keep, 0], rna[keep, 1]-rna[keep, 2],
                (rna[keep, 3]-rna[keep, 4])[:, None], mid[keep], end[keep], d["gene"], None)


def assignment(ids, group, k, salt):
    result = np.empty(len(ids), int)
    for cl in set(group):
        rows = np.flatnonzero(group == cl)
        rows = sorted(rows, key=lambda i: sha256(f"{salt}/{ids[i]}".encode()).hexdigest())
        for i, row in enumerate(rows):
            result[row] = i % k
    return result


def loss(p, y):
    return (np.linalg.norm(p-y, axis=-1)/np.sqrt(y.shape[-1])).mean(-1)


def linear(x, y, query, penalty):
    """Closed-form centered linear ridge for the fixed comparisons and the intermediate encoder."""
    scale = x.std(0)
    scale[scale < 1e-8] = 1
    z = (x-x.mean(0))/scale
    z = z-z.mean(0)
    q = (query-x.mean(0))/scale-((x-x.mean(0))/scale).mean(0)
    response = y.reshape(len(y), -1)
    dual = np.linalg.solve(z @ z.T / z.shape[1] + penalty*np.eye(len(z)), response-response.mean(0))
    return (q @ z.T / z.shape[1] @ dual).reshape(len(q), *y.shape[1:])


def stage_inputs(ids, groups, x, m, mid, end, pool, query, archive):
    targets = pool[end[pool]]
    split = assignment(ids[pool], groups[pool], 2, "v4-inner")
    train_x = np.empty((len(targets), m.shape[1]))
    assert len(archive["inner"]) == 2
    for f, record in enumerate(archive["inner"]):
        fit = pool[(split != f) & mid[pool]]
        held = pool[(split == f) & end[pool]]
        np.testing.assert_array_equal(fit, record["training"])
        np.testing.assert_array_equal(held, record["destination"])
        assert set(fit).isdisjoint(held)
        train_x[np.searchsorted(targets, held)] = linear(x[fit], m[fit], x[held], 2)
    fit = pool[mid[pool]]
    np.testing.assert_array_equal(fit, archive["encoder_rows"])
    checked(m[fit].mean(0), archive["mid_mean"], "training intermediate mean")
    return train_x, linear(x[fit], m[fit], x[query], 2)


def increment(w, x, q):
    """Apply an archived candidate to a query, checking its support against the fitting units."""
    scale = x.std(0)
    scale[scale < 1e-8] = 1
    checked(w["mx"], x.mean(0), "readout centering")
    checked(w["scale"], scale, "readout scale")
    z, target = (x-x.mean(0))/scale, (q-x.mean(0))/scale
    checked(w["support"], z, "readout training support")
    k = target @ z.T / z.shape[1]
    if w["kind"] == "cosine":
        k = k*z.shape[1]/np.maximum(np.linalg.norm(target, axis=1)[:, None], 1e-12)/np.maximum(np.linalg.norm(z, axis=1), 1e-12)
    elif w["kind"] in ("mixed", "rbf", "neighbor"):
        sq = ((target[:, None]-z[None, :])**2).mean(-1)
        radial = np.exp(-sq/2)
        k = (radial+k)/2 if w["kind"] == "mixed" else radial
    if w["kind"] == "neighbor":
        return k/np.maximum(k.sum(axis=1, keepdims=True), 1e-250) @ w["coef"]-w["offset"]
    return (k-k.mean(1, keepdims=True)-w["offset"]+w["offset"].mean()) @ w["coef"]


def audit_head(head, x, q, y_train, accepted=None, *, dev=None, trace=None, label=None):
    mean = y_train.mean(0)
    checked(head["mean"].reshape(mean.shape), mean, "readout training mean")
    pred = np.broadcast_to(mean, (len(q), *mean.shape)).copy()
    if dev is not None:
        checked(dev[label+"_base"], pred, "development mean")
        assert len(trace) == len(head["models"]) == len(METHODS)
        accepted = []
    else:
        assert [m["round"] for m in head["models"]] == accepted
    moves = []
    for i, row in enumerate(head["models"]):
        n = row["round"]
        assert row["fit"]["kind"] == METHODS[n-1]
        change = row["rate"]*increment(row["fit"], x, q).reshape(pred.shape)
        candidate = pred+change
        if dev is not None:
            t = trace[i]
            assert t["round"] == n == i+1 and t["method"] == METHODS[i] and t["rate"] == row["rate"]
            checked(candidate, dev[f"{label}_r{n:02}"], "candidate built on retained parent")
            before, after = [float(loss(p, dev["y"]).mean()) for p in (pred, candidate)]
            move = float(abs(candidate-pred).max())
            checked([before, after, move], [t["prior"], t["loss"], t["activity"]], "development decision")
            assert move > 1e-10 and row["accept"] == t["accept"] == (after < before-1e-10)
            moves.append(move)
            if row["accept"]:
                accepted.append(n)
        else:
            assert row["accept"]
        if row["accept"]:
            pred = candidate
    return pred, accepted, moves


def wrong_cost(p, truth, available, strata):
    matrix = np.full((len(p), len(p)), np.nan)
    for i in np.flatnonzero(available):
        other = available & (strata == strata[i]) & (np.arange(len(p)) != i)
        matrix[i, other] = loss(p[other], truth[i:i+1])
    return matrix


def audit_fold(name, f, k, raw, folds, path):
    ids, group, x, m, y, mid, end, genes, aux = raw
    with (path/"fit.pkl").open("rb") as stream:
        w = pickle.load(stream)
    pool = np.flatnonzero((folds != f) & (folds != (f+1)%k))
    val = np.flatnonzero(folds == (f+1)%k)
    test = np.flatnonzero((folds == f) & end)
    final = np.sort(np.r_[pool, val])
    tr, train, dv = pool[end[pool]], final[end[final]], val[end[val]]
    assert not set(pool) & set(val) and not set(final) & set(test)
    for key, value in dict(ids=ids, fold=folds, pool=pool, validation=val, test=test,
                           final_target=train, dev_target=tr).items():
        np.testing.assert_array_equal(w[key], value, err_msg=key)
    panel = np.argsort(-y[pool].var(0).mean(0), kind="stable")[:256] if name == "donor" else np.arange(len(genes))
    np.testing.assert_array_equal(panel, w["panel"])
    y, m = y[:, :, panel], m[:, panel]
    trace = json.loads((path/"trace.json").read_bytes())
    with np.load(path/"dev.npz", allow_pickle=False) as dev, np.load(path/"test.npz", allow_pickle=False) as t:
        for one, loc in [(dev, dv), (t, test)]:
            np.testing.assert_array_equal(one["ids"], ids[loc])
            checked(one["y"], y[loc], "measured contrasts")
        np.testing.assert_array_equal(t["genes"], genes[panel])
        np.testing.assert_array_equal(t["row"], test)
        da, dq = stage_inputs(ids, group, x, m, mid, end, pool, dv, w["dev_encoder"])
        fa, fq = stage_inputs(ids, group, x, m, mid, end, final, test, w["final_encoder"])
        truth = y[test]
        checked(t["predicted_mid"], fq, "D2 or donor context to centered intermediate")
        mean = np.broadcast_to(y[train].mean(0), truth.shape)
        checked(t["residual_y"], truth-mean, "residual contrasts")
        predictions, decisions, smallest = {"mean": mean}, {}, {}
        for label, (a, b, c, d) in dict(stage=(da,dq,fa,fq), direct=(x[tr],x[dv],x[train],x[test])).items():
            _, decisions[label], moves = audit_head(w["dev_"+label], a, b, y[tr], dev=dev, trace=trace[label], label=label)
            predictions[label] = audit_head(w[label], c, d, y[train], decisions[label])[0]
            predictions["fixed_"+label] = mean + linear(c, y[train], d, 4)
            smallest[label] = min(moves)
        valid = mid[test]
        np.testing.assert_array_equal(t["diagnostic_valid"], valid)
        if name == "clone":
            checked(t["observed_mid"], np.where(valid[:, None], m[test], np.nan), "observed D4 arm contrast")
            p = np.full_like(truth, np.nan)
            p[valid] = audit_head(w["stage"], fa, m[test[valid]]-m[final[mid[final]]].mean(0), y[train], decisions["stage"])[0]
            predictions["diagnostic"] = p
            both = train[mid[train]]
            np.testing.assert_array_equal(both, w["teacher_rows"])
            p = np.full_like(truth, np.nan)
            p[valid] = y[both].mean(0) + linear(m[both], y[both], m[test[valid]], 4)
            predictions["teacher"] = p
        else:
            predictions["diagnostic"] = mean + linear(aux[train][:, panel], y[train], aux[test][:, panel], 4)
        errors = {}
        for label, prediction in predictions.items():
            checked(t[label], prediction, label+" held-out predictions")
            errors[label] = loss(prediction, truth)
        for label in ("stage", "diagnostic", "teacher"):
            if label not in predictions:
                continue
            matrix = wrong_cost(predictions[label], truth, np.ones(len(test),bool) if label=="stage" else valid,
                                group[test] if name=="donor" else np.zeros(len(test)))
            key = "teacher_wrong_loss" if label == "teacher" else "wrong_"+label+"_loss"
            checked(matrix, t[key], key)
            count = np.isfinite(matrix).sum(1)
            errors[label+"_wrong"] = np.divide(np.nansum(matrix,1),count,out=np.full(len(test),np.nan),where=count>0)
        sse = [float(np.sum((predictions[c]-truth)**2)) for c in ("stage","mean")]
        return test, errors, sse, decisions, smallest


def paired(values, summary):
    d = values[np.isfinite(values)]
    assert len(d) == summary["n"]
    if len(d):
        rng = np.random.default_rng(481)
        sample = d[rng.integers(len(d),size=(5000,len(d)))].mean(1)
        checked([d.mean(), *(np.percentile(sample,[2.5,97.5]))], [summary["difference"], *summary["ci95"]], "paired summary")
        assert (sum(d < -1e-10), sum(abs(d) <= 1e-10)) == (summary["wins"],summary["ties"])


def verify(directory, paths):
    summary = json.loads((directory/"summary.json").read_bytes())
    receipt = json.loads((directory/"receipt.json").read_bytes())
    assert receipt["actions"] == list(ARMS) and receipt["pairs"] == [list(v) for v in combinations(range(4),2)]
    assert receipt["code"] == sha256(Path(__file__).with_name("trials.py").read_bytes()).hexdigest()
    report = {}
    for name, path in paths.items():
        assert sha256(path.read_bytes()).hexdigest() == receipt["inputs"][name] == INPUTS[name][1]
        data = read_panel(name, path)
        k = 3 if name == "donor" else 5
        folds = assignment(data[0],data[1],k,"v4-outer")
        records = [audit_fold(name,f,k,data,folds,directory/f"{name}-fold{f}") for f in range(k)]
        rows = np.concatenate([r[0] for r in records])
        np.testing.assert_array_equal(np.sort(rows),np.flatnonzero(data[6]))
        s = summary[name]
        assert len(rows) == s["n"]
        err = {key: np.concatenate([r[1][key] for r in records]) for key in records[0][1]}
        for method, value in s["rmse"].items():
            checked(np.nanmean(err[method]),value,method+" summary")
        for key in ("mean","fixed_direct","direct"):
            paired(err["stage"]-err[key], s["stage_minus"][key])
        paired(err["diagnostic"]-err["stage"], s["diagnostic_minus_stage"])
        for key in ("stage","diagnostic","teacher"):
            if key in err:
                paired(err[key]-err[key+"_wrong"], s[key+"_minus_wrong"])
        ss = np.sum([r[2] for r in records],axis=0)
        checked(1-ss[0]/ss[1], s["residual_r2"], "residual R2")
        for key in ("stage","direct"):
            counts = [sum(i in r[3][key] for r in records) for i in range(1,11)]
            np.testing.assert_array_equal(counts,s["accepted_folds"][key])
        report[name] = dict(units=len(rows), active_development_candidates=20*k,
                            minimum_prediction_change=min(v for r in records for v in r[4].values()),
                            accepted_by_fold=[r[3] for r in records], rmse=s["rmse"], residual_r2=s["residual_r2"],
                            diagnostic_units=int(np.isfinite(err["diagnostic"]).sum()))
    return dict(inputs=receipt["inputs"], results=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory produced by trials.py")
    parser.add_argument("--donors", type=Path, default=Path(INPUTS["donor"][0]))
    parser.add_argument("--clones", type=Path, default=Path(INPUTS["clone"][0]))
    parser.add_argument("--write", type=Path, help="Optional verification receipt")
    args = parser.parse_args()
    result = verify(args.out, {"donor":args.donors,"clone":args.clones})
    document = json.dumps(result,indent=2,allow_nan=False)
    if args.write:
        args.write.write_text(document+"\n",encoding="utf8")
    print(document)
