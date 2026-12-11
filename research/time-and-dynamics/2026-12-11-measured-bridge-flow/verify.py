"""Rescore the stored bridge study and independently compose a saved trajectory."""

import json
from pathlib import Path
import re
import sys

import numpy as np

from bridge import H, NODES, OBJECTIVES, direct, hash_file, operator, panel


def checked(x, y):
    np.testing.assert_allclose(x, y, atol=1e-11, rtol=0.)
    return float(np.max(abs(np.asarray(x)-np.asarray(y))))


def compose(actions, ops):
    whole = np.eye(3)
    for a in actions:
        whole = ops[int(a)]@whole
    return whole


def factual(scores, key, f):
    ids = [int(x) for name in f for x in re.findall(r"^"+re.escape(key)+r"_(\d+)_truth$", name)]
    assert len(ids) == scores["windows"]
    delta = []
    for method, value in scores["scores"].items():
        diffs = []
        for i in ids:
            tag = f"{key}_{i}"
            if method.endswith("_updated"):
                if tag+"_updated_truth" in f:
                    diffs.append(f[f"{tag}_{method}"]-f[tag+"_updated_truth"])
            elif method.endswith("_open_same_rows"):
                if tag+"_updated_truth" in f:
                    name = method.removesuffix("_open_same_rows")
                    pred = f[f"{tag}_{name}"][f[tag+"_roots_matching_updated"]][:,[-1]]
                    diffs.append(pred-f[tag+"_updated_truth"])
            else:
                diffs.append(f[f"{tag}_{method}"]-f[tag+"_truth"])
        delta.append(checked(np.sqrt(np.mean(np.vstack(diffs)**2,axis=0)), value))
    return max(delta), len(delta), ids[0]


def branch(scores, key, f):
    ids = [int(x) for name in f for x in re.findall(r"^"+re.escape(key)+r"_pulse_(\d+)_truth$", name)]
    assert len(ids) == scores["pairs"]
    delta = []
    for method, value in scores["scores"].items():
        d = [f[f"{key}_pulse_{i}_{method}"]-f[f"{key}_pulse_{i}_truth"] for i in ids]
        delta.append(checked(np.sqrt(np.mean(np.array(d)**2,axis=0)), value))
    return max(delta), len(delta)


def replay(field, start, key, scope, w, f):
    y = field.state[:, start+np.asarray(H), 0]
    z = field.state[:, start]
    mask = np.isfinite(z).all(axis=1) & np.isfinite(y).all(axis=1)
    assert mask.any()
    a = field.pulse[start+1:start+81]
    scale = w[f"{scope}_scale"]
    x = np.c_[z[mask]/scale, np.ones(mask.sum())]
    tag = f"{key}_{start}"
    checked(y[mask], f[tag+"_truth"])
    numerical = []
    for method in OBJECTIVES:
        for status in ("","_feedback"):
            name = method+status
            theta = w[f"{scope}_{name}"]
            ops = operator(theta, bool(status))
            first = x@compose(a[:24],ops).T
            solved = np.column_stack([x@compose(a[:h],ops)[0]*scale[0] for h in H])
            recovered = first@compose(a[24:],ops)[0]*scale[0]
            numerical.append(checked(solved[:,-1], recovered))
            numerical.append(checked(solved, f[f"{tag}_{name}"]))
    coef = {h: w[f"{scope}_direct_{h}"] for h in H}
    c = np.column_stack([direct(z[mask],a[:h],coef) for h in H])
    numerical.append(checked(c, f[f"{tag}_direct"]))
    return max(numerical), len(numerical)


def audit_quadrature():
    # For a linear path, the mean squared speed error is squared midpoint
    # discrepancy plus the variance of the field along the path.
    r = np.random.default_rng(829)
    a,b = r.normal(size=(2,63,2))
    g,bias = r.normal(size=(2,2)),r.normal(size=2)
    d = b-a
    mid = (a+b)/2@g.T+bias-d
    variance = np.mean((d@g.T)**2)/12.
    integrated = np.mean([np.mean(((a+u*d)@g.T+bias-d)**2) for u in NODES])
    return checked(np.mean(mid**2)+variance, integrated)


def verify(source, legacy, run, base=None):
    if base is None:
        summary = json.loads((run/"scores.json").read_text(encoding="utf-8"))
        frozen = {}
    else:
        summary = json.loads((run/"calibrated_scores.json").read_text(encoding="utf-8"))
        baseline = json.loads((base/"scores.json").read_text(encoding="utf-8"))
        summary["field_hashes"] = baseline["field_hashes"]
        with np.load(base/"weights.npz", allow_pickle=False) as f:
            frozen = dict(f)
    results, rebuilt, total = [], [], 0
    with np.load(run/"predictions.npz", allow_pickle=False) as f, np.load(run/"weights.npz", allow_pickle=False) as active:
        w = frozen | dict(active)
        for name, rec in summary["held_source_day"].items():
            path = source/"irregular"/(name+".npz")
            assert hash_file(path) == summary["field_hashes"][path.name]
            maximum, scored, first = factual(rec["factual"], name, f)
            b, nb = branch(rec["branch"], name, f)
            value, n = replay(panel(path), first, name, name, w, f)
            rebuilt.append(value)
            total += n
            results.append((max(maximum, b), scored+nb))
        for i, (day, well) in enumerate(summary["external_days"].items()):
            for k, rec in well.items():
                k0 = int(k)-1
                key = f"beas_{i}_{k0}"
                base = source/"beas"
                path = (base if k0 == 0 else base/"rep2")/(day+".npz")
                assert hash_file(path) == summary["field_hashes"][f"technical{k}/{path.name}"]
                maximum, scored, first = factual(rec["factual"], key, f)
                b, nb = branch(rec["branch"], key, f)
                value, n = replay(panel(path), first, key, "all", w, f)
                rebuilt.append(value)
                total += n
                results.append((max(maximum, b), scored+nb))
        for name, rec in summary["paired_plans"].items():
            p,q = [legacy/n for n in ("panel.npz","complement-panel.npz")]
            plans = [panel(x,name+"_",onset=29) for x in (p,q)]
            assert all(hash_file(x) == summary["field_hashes"][x.name] for x in (p,q))
            assert all(not field.pulse[:29].any() for field in plans)
            actual = f[f"{name}_branch_actual"]
            for m, vals in rec["models"].items():
                v = f[f"{name}_branch_{m}"]
                e = [checked(z,vals[tag]) for tag,z in (("actual",actual),("predicted",v),("abs_error",abs(v-actual)))]
                results.append((max(e), len(e)))
    print(json.dumps(dict(matched_held_scores=sum(n for _,n in results),
                          max_held_score_difference=max(e for e,_ in results),
                          independent_composition_checks=total,
                          max_composition_replay_difference=max(rebuilt),
                          physical_bridge_quadrature_error=audit_quadrature()),indent=2))


if __name__ == "__main__":
    verify(*(Path(v) for v in sys.argv[1:]))
