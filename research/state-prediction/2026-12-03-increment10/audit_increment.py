"""Independently audit frozen conditional-increment runs against the physical source panel.

Requires only NumPy. No training or inference code is imported.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


START = dict(cross=.5, rank=3, supervised=0., penalty=.25, local=.15, within=0.,
             agreement=0., gain=1., taper=0.)
PROPOSALS = [("cross", 1.), ("rank", 6), ("supervised", .65), ("penalty", .06), ("local", .65),
             ("within", .75), ("agreement", .70), ("gain", .65), ("taper", .65), ("rank", 12)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(actual, expected, name, differences):
    if np.asarray(actual).dtype.kind in "USb" or np.asarray(expected).dtype.kind in "USb":
        require(np.array_equal(actual, expected), name)
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-10, equal_nan=True, err_msg=name)
        d = np.abs(np.asarray(actual) - expected)
        finite = d[np.isfinite(d)]
        differences[name] = float(finite.max()) if finite.size else 0.


def identify(data, human):
    rep = data["rep"]
    require(np.all(np.diff(data["times"]) == 24), "Calendar is not 24-hour spaced")
    finite = np.isfinite(rep)
    valid = finite.all(-1)
    require(np.array_equal(valid, finite.any(-1)), "Partial expression profile")
    units = data["culture_ids"] if human else data["groups"]
    donors = data["donor_ids"] if human else data["ids"]
    require(len(np.unique(data["ids"])) == len(rep), "Duplicate trajectory ID")
    if not human:
        require(len(set(units)) == len(rep), "External independent unit is not one study trajectory")
    windows = {}
    for i in range(len(rep)):
        for s in range(rep.shape[1]-2):
            rows = valid[i, s:s+3]
            if any(not r.any() for r in rows):
                continue
            if human:
                ps = [data["plate_ids"][i, s+j, rows[j]].tolist() for j in (0, 1)]
                if any(len(v) != 2 for v in ps):
                    continue
                require(len(set(ps[0]+ps[1])) == 4 and "" not in ps[0]+ps[1], "Invalid physical plate IDs")
            windows.setdefault(i, []).append(s)
    return windows, units, donors


def assignment(units, donors, windows, outer, reserved):
    eligible = set(windows)
    pool = sorted({units[i] for i in eligible})
    hold_groups = set(reserved) or {outer}
    dev_group = min(set(pool)-hold_groups) if reserved else pool[(pool.index(outer)+1) % len(pool)]
    withheld = {i for i in eligible if units[i] in hold_groups}
    forbidden_donors = {donors[i] for i in withheld}
    dev = {i for i in eligible if units[i] == dev_group and donors[i] not in forbidden_donors}
    test = {i for i in eligible if units[i] == outer}
    forbidden_donors |= {donors[i] for i in dev}
    train = {i for i in eligible if units[i] not in hold_groups | {dev_group} and donors[i] not in forbidden_donors}
    for a, b in ((train, dev), (train, test), (dev, test)):
        require(a and b and not ({donors[i] for i in a} & {donors[i] for i in b}), "Donor role overlap")
        require(not ({units[i] for i in a} & {units[i] for i in b}), "Culture/study role overlap")
    return {k: np.array(sorted(v)) for k, v in (("train", train), ("dev", dev), ("test", test))}


def normalized(data, train, fixed):
    if fixed is None:
        profiles = np.nanmean(data["rep"][train], axis=2)
        abundance = profiles.mean((0, 1))
        temporal = profiles.mean(0).var(0)
        eligible = np.flatnonzero((abundance >= np.median(abundance)) & (profiles.var((0, 1)) > 1e-12))
        order = sorted(eligible.tolist(), key=lambda k: (-temporal[k], k))[:64]
    else:
        positions = {v:i for i, v in enumerate(data["genes"])}
        order = [positions[g] for g in fixed]
    require(len(set(order)) == 64, "Expected 64 distinct features")
    raw = np.take(data["rep"], order, axis=-1).astype(np.float64)
    obs = np.isfinite(raw[..., 0])
    measured = raw[obs]
    raw[obs] = (measured-measured.mean(1, keepdims=True)) / measured.std(1, keepdims=True)
    return raw, data["genes"][order]


def measured(data, units, donors, windows, selected, rep):
    i, s = np.asarray([(idx, stage) for idx in selected for stage in windows[idx]]).T
    q = dict(ids=data["ids"][i], groups=units[i], donors=donors[i], stage=s, start_hours=data["times"][s])
    counts = []
    for h, (value, halves, ids) in enumerate((("x0","origin_plates","origin_plate_ids"),
                                               ("middle","mid_plates","mid_plate_ids"),
                                               ("y","future_plates","future_plate_ids"))):
        v = rep[i, s+h]
        n = np.isfinite(v[..., 0]).sum(1)
        q[value] = np.nansum(v, axis=1) / n[:, None]
        split = []
        for j in (0, 1):
            side = v[:, j::2]
            k = np.isfinite(side[..., 0]).sum(1)
            split.append(np.nansum(side, axis=1) / np.where(k, k, np.nan)[:, None])
        q[halves] = np.stack(split, axis=1)
        counts.append(n)
        name = "plate_ids" if "plate_ids" in data else "replicate_ids"
        if name in data:
            q[ids] = data[name][i, s+h].astype(str)
    q["replicate_counts"] = np.stack(counts, axis=1)
    diff = q["mid_plates"] - q["origin_plates"]
    q["delta_a"], q["delta_b"] = diff[:, 0], diff[:, 1]
    return q


def clock(model, x):
    # Native R0 uses the identity clock metric.
    z = (x[:, None] - model["clock_reference"][:-2]) / model["clock_scale"]
    logits = -(z*z).sum(-1) / (2*z.shape[-1]*float(model["temperature"]))
    e = np.exp(logits-logits.max(1, keepdims=True))
    return e/e.sum(1, keepdims=True)


def forecast(m, x, observed=None, swaps=None):
    ref, a = m["reference"], m["axes"]
    p = clock(m, x)
    g = x.shape[-1]
    out = {key: np.zeros_like(x) for key in
           ("pred24", "extra24", "open", "direct", "sham", "drift24", "drift48", "oracle")}
    out["no_axis"] = np.zeros((len(x), a.shape[1], g))
    out["path_pred24"] = np.zeros((len(x), p.shape[1], g))
    out["path_extra24"] = np.zeros_like(out["path_pred24"])
    if swaps is not None:
        ri, oi = swaps
        out["swap_each"] = np.zeros((len(oi), g))
    for s in range(p.shape[1]):
        # r is a deviation from the stage reference, L1/L2/H advance that deviation.
        r = x-ref[s]
        first, second, direct = (m["first"][s], m["second"][s+1], m["direct"][s])
        coefficient = r @ first
        inc = coefficient @ a.T
        L2 = np.eye(g) + (second @ a.T)
        r1 = r+inc
        one = ref[s+1]+r1
        future = ref[s+2] + r1@L2
        probability = p[:, s, None]
        for k, v in (("pred24", one), ("extra24", inc), ("open", future),
                     ("sham", ref[s+2]+r@L2), ("direct", ref[s+2]+r+(r@direct)@a.T),
                     ("drift24", ref[s+1]-ref[s]), ("drift48", ref[s+2]-ref[s])):
            out[k] += probability*v
        out["path_pred24"][:, s] = one
        out["path_extra24"][:, s] = inc
        out["no_axis"] += probability[:, None] * (future[:, None] - coefficient[:, :, None]*(a.T@L2))
        if observed is not None:
            out["oracle"] += probability*(ref[s+2]+(observed-ref[s+1])@L2)
        if swaps is not None:
            out["swap_each"] += probability[ri]*(ref[s+2]+(r[ri]+inc[oi])@L2)
    out["p"] = p
    return out


def native_and_ridge(m, x):
    ref, basis, p = m["reference"], m["basis"], clock(m, x)
    forecasts = {}
    for name, hops in (("parent", (1, 1)), ("parent_direct", (2,)), ("ridge", None)):
        final = np.zeros_like(x)
        for start in range(p.shape[1]):
            r = x - ref[start]
            if hops is None:
                out = ref[start+2] + r @ m["ridge_map"]
            else:
                z = r @ basis
                tail = r - z @ basis.T
                s = start
                for h in hops:
                    nonlinear = m["open_scale"]*np.tanh(z/m["open_scale"])-z
                    z = z@m[f"open_map{h}"][s] + nonlinear*m[f"open_bend{h}"][s]
                    tail *= m["tail"]**h
                    s += h
                expr = ref[s]+z@basis.T+tail
                out = (1-m["radius"])*expr + m["radius"]*(expr-expr.mean(1, keepdims=True))/expr.std(1, keepdims=True)
            final += p[:, start, None]*out
        forecasts[name] = final
    return forecasts


def loss(x, q):
    errors = np.linalg.norm(x-q["y"], axis=1)/np.sqrt(q["y"].shape[1])
    return float(np.mean([errors[q["groups"]==g].mean() for g in np.unique(q["groups"])]))


def selections(lock, dev, diffs):
    results = {}
    for route in ("open", "direct"):
        rounds = lock["trace"][route]
        require(len(rounds) == len(PROPOSALS), "Invalid number of development rounds")
        current, config = dev[route+"_r00"], START.copy()
        rows = []
        for i, ((field, value), row) in enumerate(zip(PROPOSALS, rounds), 1):
            prop = dict(config, **{field:value})
            require(row["proposed"] == prop and row["round"] == i and row["field"] == field, "Invalid proposal")
            candidate = dev[f"{route}_r{i:02}"]
            a, b = loss(current, dev), loss(candidate, dev)
            equal([row["incumbent"],row["candidate"]], [a,b], f"round_losses/{route}/{i}", diffs)
            take = b < a-1e-12
            require(row["accepted"] == take, "Invalid round acceptance")
            delta = float(np.max(np.abs(candidate-current)))
            rows.append(dict(round=i, max_change=delta, changed_at_1e_10=delta > 1e-10, accepted=take))
            if take:
                current, config = candidate, prop
        equal(dev[route], current, f"selected/{route}", diffs)
        require(config == lock["settings"][route], "Locked configuration differs from accepted proposals")
        results[route] = dict(rounds=rows, accepted=sum(r["accepted"] for r in rows),
                              effective=sum(r["changed_at_1e_10"] for r in rows))
    return results


def one_fold(folder, data, windows, units, donors, fixed, reserved, source_sha, script_hashes):
    diffs = {}
    lock = json.loads((folder/"freeze.json").read_text(encoding="utf-8"))
    require(lock["panel_sha256"] == source_sha and lock["reserved"] == sorted(reserved), "Input/reserve fingerprint")
    for file, sig in lock["artifacts"].items():
        require(sha(folder/file) == sig, f"Frozen file fingerprint {file}")
    if script_hashes:
        require(script_hashes == lock["code_sha256"], "Source code fingerprint")
    role = assignment(units, donors, windows, folder.name, reserved)
    require({k:data["ids"][v].tolist() for k,v in role.items()} == lock["roles"], "Role manifest")
    r, genes = normalized(data, role["train"], fixed)
    require(genes.tolist() == lock["features"] and
            hashlib.sha256("\n".join(genes).encode()).hexdigest() == lock["feature_sha256"], "Feature order")
    dev, test = arrays(folder/"dev.npz"), arrays(folder/"test.npz")
    for k, file in (("dev", dev), ("test", test)):
        q = measured(data, units, donors, windows, role[k], r)
        equal(file["genes"], genes, k+"/genes", diffs)
        for name, values in q.items():
            equal(file[name], values, k+"/"+name, diffs)
    model, direct, native = [arrays(folder/(k+".npz")) for k in ("open_model", "direct_model", "native")]
    equal(native["genes"], genes, "native/genes", diffs)
    populations = np.nanmean(r[role["train"]], axis=2)
    train_units = units[role["train"]]
    ref = np.mean([populations[train_units == g].mean(0) for g in set(train_units)], axis=0)
    clock_ref = populations.mean(0)
    scale = np.maximum(.05, populations.reshape(-1, len(genes)).std(0))
    diameter = np.mean(((clock_ref[-1]-clock_ref[0])/scale)**2)
    err = np.mean(((populations-clock_ref)/scale)**2, axis=-1)
    temp = max(.01, .025*diameter, .25*np.median(err))
    for label, m in (("open",model),("direct",direct),("native",native)):
        for k,v in (("reference",ref),("clock_reference",clock_ref),("clock_scale",scale),("temperature",temp)):
            equal(m[k], v, f"{label}/{k}", diffs)
    equal(native["clock_metric"], np.eye(len(genes)), "native/clock_metric", diffs)
    rounds = selections(lock, dev, diffs)
    # Check the full-dimensional direct control's ten training-side maps and development choice.
    tq = measured(data, units, donors, windows, role["train"], r)
    s = tq["stage"]
    x, y = tq["x0"]-ref[s], tq["y"]-ref[s+2]
    gr = tq["groups"]
    w = np.asarray([1./np.count_nonzero(gr == g) for g in gr]); w /= w.sum()
    gram = (x*w[:,None]).T@x
    params = [(carry, lam) for carry in (.5,1.) for lam in (.01,.08,.4,2.,10.)]
    family, scores = [], []
    for carry, lam in params:
        penalty = max(1e-10, lam*np.trace(gram))
        slope = np.linalg.solve(gram+penalty*np.eye(len(genes)), (w[:,None]*x).T@(y-carry*x))
        matrix = slope+carry*np.eye(len(genes))
        family.append(matrix)
        trajectories = ref[2:] + (dev["x0"][:,None]-ref[:-2])@matrix
        pred = np.sum(clock(native, dev["x0"])[...,None]*trajectories, axis=1)
        scores.append(loss(pred, dev))
    equal(lock["ridge_dev_scores"], scores, "ridge/dev_scores", diffs)
    optimum = int(np.argmin(scores))
    require(list(params[optimum]) == lock["ridge_config"], "Ridge selection")
    equal(native["ridge_map"], family[optimum], "ridge/refit", diffs)
    for route, m in (("open", model), ("direct", direct)):
        equal(forecast(m, dev["x0"])[route], dev[route], "dev/frozen_"+route, diffs)
    src = test["x0"]
    swaps = np.where((test["groups"][:,None] == test["groups"]) & (test["stage"][:,None] == test["stage"])
                     & (test["donors"][:,None] != test["donors"]))
    expected = forecast(model, src, test["middle"], swaps)
    expected["same_direct"] = expected["direct"]
    expected["direct"] = forecast(direct, src)["direct"]
    expected.update(native_and_ridge(native, src))
    ri, oi = swaps
    expected.update(swap_receiver=ri, swap_source=oi, swap=np.full_like(src, np.nan), axes=model["axes"])
    for i in set(ri):
        expected["swap"][i] = expected["swap_each"][ri==i].mean(0)
    for k in ("plate_pred24", "plate_extra24", "plate_drift24", "plate_oracle_opposite"):
        expected[k] = np.full_like(test["origin_plates"], np.nan)
    for j in (0,1):
        origin = test["origin_plates"][:,j]
        ok = np.isfinite(origin[:,0])
        if ok.any():
            part = forecast(model, origin[ok])
            for k in ("pred24","extra24","drift24"):
                expected["plate_"+k][ok,j] = part[k]
        truth = test["delta_b" if j == 0 else "delta_a"]
        ok &= np.isfinite(truth[:,0])
        if ok.any():
            expected["plate_oracle_opposite"][ok,j] = forecast(model, origin[ok], origin[ok]+truth[ok])["oracle"]
    for k,v in expected.items():
        equal(test[k], v, "replay/"+k, diffs)
    equal(test["open"]-test["sham"], (test["open"][:,None]-test["no_axis"]).sum(1), "axis_additivity", diffs)
    return dict(outer=folder.name, train_groups=sorted(set(units[role["train"]])),
                dev_groups=sorted(set(units[role["dev"]])), roles={k:len(v) for k,v in role.items()},
                observations=len(test["ids"]), distinct_outer_donors=len(set(test["donors"])),
                double_change_windows=int(np.isfinite(test["delta_b"][:,0]).sum()),
                origin_counts_by_stage=np.bincount(test["stage"],minlength=len(ref)-2).tolist(),
                study_replicate_counts=test["replicate_counts"].tolist(), rounds=rounds,
                output_keys_checked=sorted(expected), maximum_absolute_difference=max(diffs.values()), differences=diffs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Output root containing study folders")
    parser.add_argument("--study", required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="Prior-order JSON for Cuomo")
    parser.add_argument("--reserve", nargs="+", default=[])
    parser.add_argument("--fold", help="Audit a single named test fold")
    parser.add_argument("--repo", type=Path, help="Also verify hashes of original repository code")
    a = parser.parse_args()
    data = arrays(a.panel)
    h = a.study == "cuomo"
    fixed = None
    if h:
        features = a.features or Path(__file__).resolve().parents[1]/"2026-12-03-reliability10/sources/human/previous-overlap.json"
        doc = json.loads(features.read_text(encoding="utf-8"))
        fixed = doc.get("genes_in_prior_order", doc.get("features"))
        require(fixed is not None, "Missing fixed Cuomo feature list")
    w, units, donors = identify(data, h)
    eligible = sorted({units[i] for i in w})
    expected = sorted(a.reserve) or eligible
    if a.fold:
        require(a.fold in expected, "Unknown fold")
        expected = [a.fold]
    else:
        actual = sorted(p.name for p in (a.run/a.study).iterdir() if p.is_dir())
        require(expected == actual, f"Expected {expected}, observed {actual}")
    code = {}
    if a.repo:
        sources = [Path(__file__).with_name("experiment.py"), Path(__file__).with_name("increment.py"),
                   a.repo/"src/world/physical_time.py", a.repo/"research/time-and-duration/2026-12-02-latent-time10/main/model.py",
                   a.repo/"research/2026-12-03-horizon10/transition.py", a.repo/"research/2026-12-03-reliability10/reliability.py"]
        code = {f.name:sha(f) for f in sources}
    panel_sig = sha(a.panel)
    folds = [one_fold(a.run/a.study/fold,data,w,units,donors,fixed,a.reserve,panel_sig,code) for fold in expected]
    report = dict(study=a.study, input_sha256=panel_sig, source_code_checked=bool(code), joint_reserve=a.reserve,
                  eligible_units=eligible, eligible_trajectories=len(w),
                  eligible_unique_donors_or_study_rows=len({donors[i] for i in w}),
                  eligible_windows=sum(map(len,w.values())), folds=folds,
                  maximum_absolute_difference=max(r["maximum_absolute_difference"] for r in folds))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(a.study, len(folds), "folds audited, max abs", report["maximum_absolute_difference"])


if __name__ == "__main__":
    main()
