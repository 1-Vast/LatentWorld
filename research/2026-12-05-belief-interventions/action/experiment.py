"""Fixed-window latent response classes with decision-time phenotypic filtering."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

source = Path("/root/autodl-tmp/lcw_decision_mixed.lRrZd0oe")
sys.path.insert(0, str(source))
import decision as orig

DAYS = 14.0
WIDTHS = (.5, 1., 2.)
NOISE = (.5, 1.5)
DIRECT = [(kind, size) for kind, sizes in (("ridge", orig.RIDGE), ("nn", orig.WIDTH)) for size in sizes]
MODES = [(width, noise) for width in WIDTHS for noise in NOISE]


def parent(row):
    return row["line"].split("_")[0]


def change_features(gradient):
    return np.stack((gradient[..., 1] - gradient[..., 0], gradient.mean(-1)), axis=-1)


def prior_features(row):
    return orig.features(row, row["a0"], "start")


def variant_feature(row, kind):
    if kind == "open":
        return prior_features(row)
    if kind == "ratio":
        return np.r_[prior_features(row), change_features(np.log(row["a1"] / row["a0"]))[0],
                     orig.z(row["a1"])[1]]
    return orig.features(row, row["a1"], "middle")


def fit_template(rows, width, noise):
    x = np.stack([prior_features(r) for r in rows])
    g1 = np.stack([np.log(r["a1"] / r["a0"]) for r in rows])
    g2 = np.stack([r["growth"] for r in rows])
    # Temper correlated rotations: assign one class per physical menu.
    group = sorted({r["group"] for r in rows})
    delta = change_features(g1)
    trait = [delta[[r["group"] == key for r in rows], 0].mean() for key in group]
    levels = {}
    for c, indices in enumerate(np.array_split(np.argsort(trait, kind="stable"), 3)):
        for index in indices:
            levels[group[index]] = c
    labels = np.array([levels[r["group"]] for r in rows])
    means = np.stack([delta[labels == c].mean(0) for c in range(3)])
    sigma = np.maximum(.10, np.sqrt(np.mean((delta - means[labels]) ** 2, axis=0))) * noise
    return dict(x=x, xscale=x.std(0).clip(min=.15), labels=labels, sigma=sigma, width=width,
                daily1=g1 / DAYS, daily2=g2 / DAYS)


def softmax(v):
    e = np.exp(v - np.max(v))
    return e / e.sum()


def components(model, row):
    d = np.mean(((model["x"] - prior_features(row)) / model["xscale"]) ** 2, axis=1)
    logits = -d / (2 * model["width"] ** 2)
    prior, rate1, rate2 = [], [], []
    for c in range(3):
        ix = model["labels"] == c
        w = softmax(logits[ix])
        prior.append(np.logaddexp.reduce(logits[ix]))
        rate1.append(w @ model["daily1"][ix])
        rate2.append(np.einsum("i,ijk->jk", w, model["daily2"][ix]))
    return softmax(np.asarray(prior)), np.stack(rate1), np.stack(rate2)


def utility(midpoints, growth):
    weights = midpoints / midpoints.sum(-1, keepdims=True)
    return np.log(np.sum(weights[:, None, :] * np.exp(growth), axis=-1))


def forecast(model, row, kind, *, delta=None, freeze=False, reset=False, skip=False):
    p, rate1, rate2 = components(model, row)
    mids = row["a0"] * np.exp(DAYS * rate1)
    g2 = DAYS * rate2
    if kind == "open":
        if skip:
            mids[:] = row["a0"] * np.exp(DAYS * model["daily1"].mean(0))
        if delta is not None:
            # Transfer only the donor's expected log displacement; keep own start and spread.
            mids *= np.exp(delta - p @ (DAYS * rate1))
        if reset:
            return sum(p[i] * (p @ utility(np.repeat(mid[None], len(p), axis=0), g2))
                       for i, mid in enumerate(mids))
    else:
        log_change = np.log(row["a1"] / row["a0"]) if delta is None else delta
        z = change_features(log_change)
        v = change_features(DAYS * rate1)
        dims = 1 if kind == "ratio" else 2
        if not freeze:
            loglike = -.5 * np.sum(((v[:, :dims] - z[:dims]) / model["sigma"][:dims]) ** 2, axis=-1)
            p = softmax(np.log(np.maximum(p, 1e-300)) + loglike)
        # All three actions use exactly the same filtered state. The composition
        # is observed even in the ratio-only arm; total cancels in growth per cell.
        mids = np.repeat((row["a0"] * np.exp(log_change))[None], len(p), axis=0)
    return p @ utility(mids, g2)


def baseline(train, test, kind, param):
    fn = orig.fit_fn(np.stack([variant_feature(r, kind) for r in train]), np.stack([r["y"] for r in train]), *param)
    return fn(np.stack([variant_feature(r, kind) for r in test]))


def inner_key(r, outer):
    if outer == "system":
        return r["line"]
    return r["key"]


def tune(train, outer, kind, family):
    options = MODES if family == "belief" else DIRECT
    keys = sorted({inner_key(r, outer) for r in train})
    if len(keys) < 2:
        raise RuntimeError("at least two inner groups required")
    scores = []
    for par in options:
        preds, true = [], []
        for key in keys:
            a = [r for r in train if inner_key(r, outer) != key]
            b = [r for r in train if inner_key(r, outer) == key]
            if family == "belief":
                model = fit_template(a, *par)
                preds.extend([forecast(model, r, kind) for r in b])
            else:
                preds.extend(baseline(a, b, kind, par))
            true.extend([r["y"] for r in b])
        score = orig.loss(np.stack(true), np.stack(preds))
        scores.append((round(score["regret"], 10), score["centered_rmse"]))
    return options[min(range(len(options)), key=lambda i: scores[i])]


def run(rows):
    # Old predictions use the same physical rows and measurement transforms.
    old = json.loads((source / "predictions.json").read_text())
    archive = {(r["scope"], r["line"], r["dose"], r["mix"], r["sentinel"]):r for r in old}
    result, selections, weights = [], [], {}
    scopes = {"dose": lambda a,b: a["line"] == b["line"] and a["dose"] != b["dose"],
              "system": lambda a,b: a["line"] != b["line"],
              "parent": lambda a,b: parent(a) != parent(b)}
    for scope, include in scopes.items():
        for key in sorted({r["key"] for r in rows}):
            test = [r for r in rows if r["key"] == key]
            train = [r for r in rows if include(r,test[0])]
            assert not {r["group"] for r in train} & {r["group"] for r in test}
            predictions = [dict() for _ in test]
            for kind in ("open","ratio","full"):
                best = tune(train,scope,kind,"belief")
                direct = tune(train,scope,kind,"direct")
                model = fit_template(train,*best)
                name = "/".join(map(str,(scope,*key,kind)))
                for field,value in model.items():
                    weights[name+"/"+field] = np.asarray(value)
                selections.append(dict(fold=name,belief=best,direct=direct))
                yhat = baseline(train,test,kind,direct)
                for i,r in enumerate(test):
                    out = predictions[i]
                    out["direct_"+kind] = [yhat[i]]
                    out["belief_"+kind] = [forecast(model,r,kind)]
                    if kind == "open":
                        out["skip"] = [forecast(model,r,kind,skip=True)]
                        out["reset_independent_modes"] = [forecast(model,r,kind,reset=True)]
                    else:
                        out["freeze_"+kind] = [forecast(model,r,kind,freeze=True)]
                    swapped = []
                    for donor in test:
                        if donor["sentinel"] != r["sentinel"] or donor["m"] == r["m"]:
                            continue
                        if kind == "open":
                            prior, rate, _ = components(model,donor)
                            delta = prior @ (rate * DAYS)
                        else:
                            delta = np.log(donor["a1"] / donor["a0"])
                        swapped.append(forecast(model,r,kind,delta=delta))
                    out["swap_"+kind] = swapped
            for r,out in zip(test,predictions):
                out["common"] = [np.mean([s["y"] for s in train],axis=0)]
                if scope != "parent":
                    old_key=("other_doses" if scope=="dose" else "other_systems",r["line"],r["dose"],(1+r["m"])*.25,r["sentinel"])
                    rec=archive[old_key]
                    for name, v in (("y",r["y"]),("d0",r["a0"]),("d14",r["a1"])):
                        np.testing.assert_allclose(v,rec[name],rtol=1e-12)
                    for name in ["direct_observed","sub_observed","sub_predicted","start_direct"]:
                        out["archive_"+name]=[rec["pred"][name]]
                result.append(dict(scope=scope,line=r["line"],dose=r["dose"],mix=r["m"],sentinel=r["sentinel"],y=r["y"].tolist(),
                                   pred={k:np.asarray(v).tolist() for k,v in out.items()}))
    return result,selections,weights


def summarize(records):
    out={}
    for scope in ("dose","system","parent"):
        subset=[r for r in records if r["scope"]==scope]
        report={}
        for line in ["all",*sorted({r["line"] for r in subset})]:
            rr = [r for r in subset if line=="all" or r["line"]==line]
            by_method={}
            for method in rr[0]["pred"]:
                menus=defaultdict(list)
                changed={}
                for r in rr:
                    truth=np.asarray(r["y"])[None]
                    choices = []
                    for value in r["pred"][method]:
                        s=orig.loss(truth,np.asarray(value)[None])
                        choices.append(s)
                    menus[r["line"],r["dose"],r["mix"]].append(choices)
                means=[{metric:np.mean([np.mean([draw[metric] for draw in choice]) for choice in vals])
                        for metric in vals[0][0]} for vals in menus.values()]
                by_method[method]={metric:float(np.mean([v[metric] for v in means])) for metric in means[0]}
            report[line]=dict(menus=len(menus),rotations=len(rr),methods=by_method)
        out[scope]=report
    return out


if __name__ == "__main__":
    rows=[r for r in orig.extract() if r["y"] is not None]
    records,selections,weights=run(rows)
    np.savez_compressed("weights.npz", **weights)
    for name,obj in (("predictions",records),("scores",summarize(records)),("selections",selections)):
        Path(name+".json").write_text(json.dumps(obj,sort_keys=True,allow_nan=False,indent=None if name=="predictions" else 2))
